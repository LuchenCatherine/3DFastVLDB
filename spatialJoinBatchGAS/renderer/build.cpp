// Index construction: bulk build of one side (buildSide), batch capacity K*,
// batched GAS builds, per-batch rebuilds, batch lookup tables and the IAS.

#include <climits>
#include <map>
#include <mutex>
#include <unordered_map>
#include "renderer/SpatialJoinRenderer2.h"
#include "partition/partition.h"
#include "edge_dedup/edge_dedup.h"
#include <cstdlib>

#include <algorithm>
#include <unordered_set>
#include <omp.h>

namespace rtspatial3d {

    // Read once; a missing or non-positive variable keeps the default.
    const SpatialJoinRenderer::MachineConstants& SpatialJoinRenderer::machineConstants()
    {
        static const MachineConstants mc = [] {
            MachineConstants m;
            auto read = [](const char* name, double& v) {
                const char* e = std::getenv(name);
                if (!e || !*e) return;
                const double x = std::atof(e);
                if (x > 0) v = x;
                else std::cerr << "#spatial join: ignoring " << name << "=" << e << " (must be > 0)" << std::endl;
            };
            read("RTSJ_KSTAR_C", m.c);
            read("RTSJ_KSTAR_D", m.d);
            read("RTSJ_KSTAR_B1", m.b1);
            read("RTSJ_KSTAR_E", m.e);
            read("RTSJ_OWNED_DELTA", m.delta);
            return m;
        }();
        return mc;
    }

    int SpatialJoinRenderer::kStar(long long n, double tbar, double nU)
    {
        if (n <= 0) return 1;
        const MachineConstants& mc = machineConstants();
        const double d = mc.d + (nU > 0 ? mc.b1 / nU : 0.0);
        const double k = std::sqrt(d * (double)n / (mc.c * std::max(1.0, tbar)));
        return (int)std::max(1LL, std::min<long long>(n, std::llround(k)));
    }

    // Eq. kstar-own: the smallest owned capacity whose batch overhead
    // e*p/K (plus the amortized build overhead b1/n_U per batch) is at most
    // delta times the per-triangle work c'*p*tbar; p cancels.
    int SpatialJoinRenderer::ownedKStar(int p, double tbar, double nU)
    {
        if (p <= 1) return 1;
        const MachineConstants& mc = machineConstants();
        const double overhead = mc.e + (nU > 0 ? mc.b1 / nU : 0.0);
        const double k = std::ceil(overhead / (mc.delta * mc.c * std::max(1.0, tbar)));
        return (int)std::max(1.0, std::min((double)p, k));
    }

    // Bulk-build set A's index (buildSide) and set the launch width.
    void SpatialJoinRenderer::render(const std::vector<TriangleMesh>& models, const int launchDim)
    {
        buildSide(sideA, models);
        std::cout << "#spatial join: launchDim: " << launchDim << std::endl;
        launchParams.dimension_x = launchDim;
    }

    // Free every device buffer of a side and reset its state (the SBT
    // high-water mark and the capacity settings from the environment stay).
    void SpatialJoinRenderer::releaseSide(JoinSide& s)
    {
        for (auto* v : {&s.vertexBuffers, &s.indexBuffers, &s.gasBuffers})
            for (CUDABuffer& b : *v) b.free();
        for (CUDABuffer* b : {&s.mergedVertexBuffer,
                              &s.edgeIndexBuffer, &s.edgeToMeshIdBuffer, &s.iasBuffer,
                              &s.batchOffsetBuffer, &s.flatBatchObjectIdsBuffer})
            b->free();
        s.vertexBuffers.clear(); s.indexBuffers.clear(); s.gasBuffers.clear(); s.traversables.clear();
        s.ias = 0;
        s.mergedVertexCapacity = s.edgeCapacity = 0;
        s.objEdgeRange.clear();
        s.units.clear(); s.unitBoxes.clear(); s.unitTriangles.clear();
        s.objectUnits.clear(); s.objectGroup.clear();
        s.grouper = SpatialGrouper();
        s.unitEdgeRange.clear();
        s.cullBvh = BoxBVH();
        s.cullValid = s.cullDirty = s.cullPending = s.partitioned = false;
        s.cullUpdate = BoxBVH::Update();
        s.cullFirstNewUnit = -1;
        s.touchIndex = VertexIndex();
        s.touchIndexValid = false;
        s.pendingInserts.clear();
        s.numLive = 0;
        s.built = false;
        touchPairsValid = false;
    }

    // Bulk-build one side's index from scratch: partition large objects into
    // units, upload and merge meshes, extract unique edges, group units into
    // batches, build one GAS per batch, the IAS over all batches, and the
    // culling index over the unit boxes.
    SpatialJoinRenderer::BuildTimes SpatialJoinRenderer::buildSide(JoinSide& s, const std::vector<TriangleMesh>& models)
    {
        typedef std::chrono::high_resolution_clock Clock;
        auto sec = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        const std::string set = std::string("set ") + s.label();
        BuildTimes bt;
        auto tStart = Clock::now();
        releaseSide(s);
        s.numLive = (int)models.size();

        // split large objects into pieces (partition.h); others are one unit
        PartitionResult part = partitionLargeObjects(models, partitionMinTrisFromEnv(), pieceTrisFromEnv());
        bt.partition = part.seconds;
        std::cout << "#spatial join: preprocess: partition (" << set << "): " << part.numPartitioned << " of " << models.size()
                   << " objects split into pieces of <= " << pieceTrisFromEnv() << " triangles (threshold "
                   << partitionMinTrisFromEnv() << "), " << part.units.size() << " units, took "
                   << part.seconds << " seconds" << std::endl;

        auto tUpload = Clock::now();
        uploadMeshData(s, models, &part.pieceOrderedIndex);
        bt.upload = sec(tUpload, Clock::now());
        std::cout << "#spatial join: preprocess: upload (H2D transfer, " << set << ") took " << bt.upload << " seconds" << std::endl;

        auto tMerge = Clock::now();
        mergeVertices(models, s.mergedVertexBuffer);
        // mergeVertices() allocates an exact fit and lays objects out
        // contiguously in input order
        s.mergedVertexCapacity = s.mergedVertexBuffer.size;
        bt.merge = sec(tMerge, Clock::now());
        std::cout << "#spatial join: preprocess: mergeMesh (CPU: flatten to single triangle rep + object mapping, " << set << ") took "
                   << bt.merge << " seconds" << std::endl;

        auto tEdge = Clock::now();
        {
            std::vector<vec2i> edgeIndices;
            std::vector<int> edgeToMeshId;
            extractUniqueEdges(models, edgeIndices, edgeToMeshId, &part.pieceOrderedIndex, &part.units, &s.unitEdgeRange, &s.objEdgeRange);
            std::vector<std::vector<vec3i>>().swap(part.pieceOrderedIndex); // uploaded and edges extracted; free the host copy
            s.edgeIndexBuffer.alloc_and_upload(edgeIndices);
            s.edgeToMeshIdBuffer.alloc_and_upload(edgeToMeshId);
            s.edgeCapacity = s.edgeIndexBuffer.size;
            size_t numTriangles = 0;
            for (const TriangleMesh& m : models) numTriangles += m.index.size();
            std::cout << "#spatial join: [extractUniqueEdges] " << set << ": " << edgeIndices.size()
                       << " unique edges (raw would be " << (3 * numTriangles) << ")" << std::endl;
        }
        bt.edgeDedup = sec(tEdge, Clock::now());
        std::cout << "#spatial join: preprocess: extractUniqueEdges (CPU: OpenMP dedup + H2D upload, " << set << ") took "
                   << bt.edgeDedup << " seconds" << std::endl;

        // shared-vertex contact index (touch.h)
        if (touchEnabledFromEnv()) {
            auto tTouch = Clock::now();
            std::vector<std::pair<const vec3f*, size_t>> objs(models.size());
            for (size_t i = 0; i < models.size(); i++) objs[i] = {models[i].vertex.data(), models[i].vertex.size()};
            s.touchIndex.build(objs);
            s.touchIndexValid = true;
            bt.touch = sec(tTouch, Clock::now());
            std::cout << "#spatial join: preprocess: touch index (" << set << ", " << s.touchIndex.size() << " distinct object vertices) took "
                       << bt.touch << " seconds" << std::endl;
        }

        auto tAs = Clock::now();
        // unit <-> object mapping for incremental insert/remove
        s.units = std::move(part.units);
        s.unitBoxes.resize(s.units.size());
        s.unitTriangles.resize(s.units.size());
        s.objectUnits.assign(models.size(), {});
        for (int u = 0; u < (int)s.units.size(); u++) {
            s.unitBoxes[u] = s.units[u].box;
            s.unitTriangles[u] = (long long)s.units[u].triCount;
            s.objectUnits[s.units[u].objectId].push_back(u);
        }
        for (const TriangleMesh& m : models) s.objectGroup.push_back(m.group);
        buildBatchedGAS(s, models);
        auto tIas = Clock::now();
        s.ias = s.traversables.empty() ? 0 : buildIAS(s.traversables, s.iasBuffer);
        auto tAsEnd = Clock::now();
        bt.ias = sec(tIas, tAsEnd);
        bt.accelBuild = sec(tAs, tAsEnd);
        if (s.isB)
            std::cout << "#spatial join: query-side IAS build took " << bt.ias << " seconds ("
                       << s.traversables.size() << " instance(s))" << std::endl;

        // culling index over the unit boxes (cull.h)
        auto tCull = Clock::now();
        {
            std::vector<int> ids(s.units.size());
            for (int u = 0; u < (int)ids.size(); u++) ids[u] = u;
            s.cullBvh.build(s.unitBoxes, ids);
            s.cullValid = true;
            s.partitioned = part.numPartitioned > 0;
            uploadGpuCull(s.gpuCull, s.cullBvh, s.unitBoxes, s.unitEdgeRange);
        }
        bt.cullIndex = sec(tCull, Clock::now());
        std::cout << "#spatial join: preprocess: cull index (" << set << ", " << s.units.size() << " unit boxes) took "
                   << bt.cullIndex << " seconds" << std::endl;
        std::cout << "#spatial join: preprocess: " << (s.isB ? "set-B" : "set-A") << " GAS+IAS build took " << bt.accelBuild << " seconds"
                   << " (of which IAS=" << bt.ias << "s)" << std::endl;

        size_t gasTotalBytes = 0;
        for (const auto& gb : s.gasBuffers) gasTotalBytes += gb.sizeInBytes;
        const size_t iasBytes = s.iasBuffer.sizeInBytes;
        std::cout << "#spatial join: preprocess: " << (s.isB ? "set-B" : "set-A") << " accel structure sizes -- "
                   << "GAS total (sum of " << s.gasBuffers.size() << " compacted batched GAS, "
                   << models.size() << " objects) = " << gasTotalBytes
                   << " bytes (" << (gasTotalBytes / 1024.0 / 1024.0) << " MB), IAS = " << iasBytes
                   << " bytes (" << (iasBytes / 1024.0 / 1024.0) << " MB), TOTAL = " << (gasTotalBytes + iasBytes)
                   << " bytes (" << ((gasTotalBytes + iasBytes) / 1024.0 / 1024.0) << " MB), n_objects=" << models.size() << std::endl;

        s.built = true;
        bt.total = sec(tStart, Clock::now());
        std::cout << "#spatial join: preprocess breakdown (" << set << ") -- partition: " << bt.partition
                   << "s, upload: " << bt.upload
                   << "s, merge: " << bt.merge
                   << "s, edge-dedup: " << bt.edgeDedup
                   << "s, accel-build: " << bt.accelBuild
                   << "s, cull-index: " << bt.cullIndex
                   << "s, " << (s.isB ? "TOTAL build" : "TOTAL render()") << ": " << bt.total << "s" << std::endl;
        return bt;
    }

    // Rebuild one batch's GAS (compacted) from the side's leaf leafIdx and
    // the resident per-object buffers. Inserts and removes only rebuild the
    // batches they touched.
    void SpatialJoinRenderer::rebuildLeafGAS(JoinSide& s, int leafIdx)
    {
        const auto& unitIndices = s.grouper.leaves[leafIdx].unitIndices;
        const int M = (int)unitIndices.size();

        std::vector<OptixBuildInput> triangleInputs(M);
        std::vector<CUdeviceptr> dVertices(M), dIndices(M);
        std::vector<uint32_t> triangleInputFlags(M, OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL);

        for (int k = 0; k < M; k++) {
            const Unit& unit = s.units[unitIndices[k]];
            const int objIdx = unit.objectId;
            dVertices[k] = s.vertexBuffers[objIdx].d_pointer();
            dIndices[k]  = s.indexBuffers[objIdx].d_pointer() + unit.triBegin * sizeof(vec3i);

            triangleInputs[k] = {};
            triangleInputs[k].type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
            triangleInputs[k].triangleArray.vertexFormat        = OPTIX_VERTEX_FORMAT_FLOAT3;
            triangleInputs[k].triangleArray.vertexStrideInBytes = sizeof(vec3f);
            triangleInputs[k].triangleArray.numVertices         = (int)s.vertexBuffers[objIdx].size;
            triangleInputs[k].triangleArray.vertexBuffers       = &dVertices[k];
            triangleInputs[k].triangleArray.indexFormat         = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
            triangleInputs[k].triangleArray.indexStrideInBytes  = sizeof(vec3i);
            triangleInputs[k].triangleArray.numIndexTriplets    = (int)unit.triCount;
            triangleInputs[k].triangleArray.indexBuffer         = dIndices[k];
            triangleInputs[k].triangleArray.flags               = &triangleInputFlags[k];
            triangleInputs[k].triangleArray.numSbtRecords       = 1;
        }

        OptixAccelBuildOptions accelOptions = {};
        accelOptions.buildFlags            = OPTIX_BUILD_FLAG_NONE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        accelOptions.motionOptions.numKeys = 1;
        accelOptions.operation             = OPTIX_BUILD_OPERATION_BUILD;

        OptixAccelBufferSizes bufferSizes;
        OPTIX_CHECK(optixAccelComputeMemoryUsage(optixContext, &accelOptions, triangleInputs.data(), M, &bufferSizes));

        CUDABuffer tempBuffer, outputBuffer, compactedSizeBuffer;
        tempBuffer.alloc(bufferSizes.tempSizeInBytes);
        outputBuffer.alloc(bufferSizes.outputSizeInBytes);
        compactedSizeBuffer.alloc(sizeof(uint64_t));

        OptixAccelEmitDesc emitDesc = {};
        emitDesc.type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
        emitDesc.result = compactedSizeBuffer.d_pointer();

        OptixTraversableHandle handle;
        OPTIX_CHECK(optixAccelBuild(optixContext, stream, &accelOptions, triangleInputs.data(), M,
            tempBuffer.d_pointer(), tempBuffer.sizeInBytes,
            outputBuffer.d_pointer(), outputBuffer.sizeInBytes,
            &handle, &emitDesc, 1));
        CUDA_SYNC_CHECK();

        uint64_t compactedSize;
        compactedSizeBuffer.download(&compactedSize, 1);

        s.gasBuffers[leafIdx].resize(compactedSize);
        OPTIX_CHECK(optixAccelCompact(optixContext, stream, handle,
            s.gasBuffers[leafIdx].d_pointer(), s.gasBuffers[leafIdx].sizeInBytes, &handle));
        CUDA_SYNC_CHECK();
        s.traversables[leafIdx] = handle;

        outputBuffer.free();
        tempBuffer.free();
        compactedSizeBuffer.free();
    }

    // Rebuild the GAS of every dirty batch. Returns {batches, units, triangles}
    // rebuilt.
    std::array<long long, 3> SpatialJoinRenderer::rebuildDirtyLeaves(JoinSide& s, const std::vector<char>& dirty)
    {
        std::array<long long, 3> rebuilt = {0, 0, 0};
        for (int leafIdx = 0; leafIdx < (int)dirty.size(); leafIdx++) {
            if (!dirty[leafIdx]) continue;
            rebuilt[0] += 1;
            rebuilt[1] += (long long)s.grouper.leaves[leafIdx].unitIndices.size();
            rebuilt[2] += s.grouper.leaves[leafIdx].triangleCount;
            rebuildLeafGAS(s, leafIdx);
        }
        return rebuilt;
    }

    // Regenerate the flat batch -> object-id tables the any-hit program reads
    // from the side's leaves.
    void SpatialJoinRenderer::uploadFlatTables(JoinSide& s)
    {
        const int numBatches = (int)s.grouper.leaves.size();
        std::vector<int> batchOffset(numBatches);
        std::vector<int> flatParentIds;
        flatParentIds.reserve(s.unitBoxes.size());
        for (int b = 0; b < numBatches; b++) {
            batchOffset[b] = (int)flatParentIds.size();
            // the any-hit program resolves hits to OBJECT ids
            for (int unitId : s.grouper.leaves[b].unitIndices) flatParentIds.push_back(s.units[unitId].objectId);
        }
        s.batchOffsetBuffer.free();
        s.flatBatchObjectIdsBuffer.free();
        if (numBatches > 0) {
            s.batchOffsetBuffer.alloc_and_upload(batchOffset);
            s.flatBatchObjectIdsBuffer.alloc_and_upload(flatParentIds);
        }
    }

    void SpatialJoinRenderer::refreshIndex(JoinSide& s)
    {
        uploadFlatTables(s);
        if (!s.traversables.empty()) {
            s.ias = buildIAS(s.traversables, s.iasBuffer);
        } else {
            s.iasBuffer.free();
            s.ias = 0;
        }
    }

    // Bulk build for one side: group units into batches (SpatialGrouper),
    // build one compacted GAS per batch in memory-bounded waves, and upload
    // the flat batch -> object-id lookup tables used by the any-hit program
    // (hits resolve via instanceId = batch and sbtGASIndex = slot in batch).
    void SpatialJoinRenderer::buildBatchedGAS(JoinSide& s, const std::vector<TriangleMesh>& models)
    {
        // "obj" in names below means unit
        const std::vector<Unit>& units = s.units;
        const std::vector<AABB>& objBoxes = s.unitBoxes;
        const std::vector<long long>& objTriangleCounts = s.unitTriangles;
        std::vector<CUDABuffer>& vertexBuffers = s.vertexBuffers;
        std::vector<CUDABuffer>& indexBuffers = s.indexBuffers;
        std::vector<CUDABuffer>& gasBuffers = s.gasBuffers;
        std::vector<OptixTraversableHandle>& traversables = s.traversables;
        CUDABuffer& batchOffsetBuffer = s.batchOffsetBuffer;
        CUDABuffer& flatBatchObjectIdsBuffer = s.flatBatchObjectIdsBuffer;
        const int N = (int)units.size();
        if (N == 0) return;

        auto tGroupStart = std::chrono::high_resolution_clock::now();

        // ---- Batch capacities (max units per batch). Shared batches hold
        // small objects (one unit each), capacity sharedK = Eq. kstar; owned
        // batches hold one partitioned object's pieces, capacity Eq.
        // kstar-own per object (ownedCap). RTSJ_BATCH_CAPACITY fixes both
        // (value in s.sbtCapacity); RTSJ_OWNED_CAPACITY fixes owned only. ----
        const bool autoKStarUsed = !s.capacityFromEnv;
        const bool batchPerObject = batchPerObjectFromEnv();
        const bool ownedFromEnv = s.ownedCapacityFromEnv > 0;

        // small objects (shared batches); units are contiguous per object
        long long totalTris = 0, sharedUnits = 0, sharedTris = 0;
        for (long long t : objTriangleCounts) totalTris += t;
        for (int u = 0; u < N;) {
            int v = u;
            while (v < N && units[v].objectId == units[u].objectId) v++;
            if (v - u == 1) { sharedUnits++; sharedTris += objTriangleCounts[u]; }
            u = v;
        }
        const bool anyOwned = sharedUnits < N;

        // sharedK: the fixed K, else Eq. kstar over the small objects. A side
        // with no small objects still needs it for small objects inserted
        // later, so it is estimated from all units.
        int sharedK = s.sbtCapacity;
        if (autoKStarUsed)
            sharedK = (batchPerObject && sharedUnits > 0)
                ? kStar(sharedUnits, (double)sharedTris / sharedUnits, s.expectedUpdates)
                : kStar(N, (double)totalTris / N, s.expectedUpdates);

        s.ownedCapacity = ownedFromEnv ? s.ownedCapacityFromEnv : s.sbtCapacity; // read by inserts
        s.autoCapacity = autoKStarUsed;
        s.grouper = makeGrouper(sharedK);
        SpatialGrouper& grouper = s.grouper;
        // Per-object batching (RTSJ_BATCH_PER_OBJECT, default 1): a
        // partitioned object's pieces are grouped only among themselves into
        // batches it owns (Leaf::owner), so inserting/removing it only
        // adds/drops its own batches. Single-unit objects share batches.
        // Relies on units being contiguous per object (partition.h).
        int ownedMin = INT_MAX, ownedMax = 0; // realized owned capacities (log)
        if (batchPerObject) {
            std::vector<SpatialGrouper::Leaf> leaves;
            std::vector<int> singles; // units of unpartitioned objects
            // owned capacity of the object whose units are [u, v)
            auto ownedCap = [&](int u, int v) {
                const int p = v - u;
                int k;
                if (ownedFromEnv) k = std::max(1, std::min(s.ownedCapacityFromEnv, p));
                else if (autoKStarUsed) {
                    long long t = 0;
                    for (int w = u; w < v; w++) t += objTriangleCounts[w];
                    k = ownedKStar(p, (double)t / p, s.expectedUpdates);
                } else k = sharedK;
                ownedMin = std::min(ownedMin, k); ownedMax = std::max(ownedMax, k);
                return k;
            };
            for (int u = 0; u < N;) {
                int v = u;
                while (v < N && units[v].objectId == units[u].objectId) v++;
                if (v - u == 1) {
                    singles.push_back(u);
                } else {
                    std::vector<AABB> b(objBoxes.begin() + u, objBoxes.begin() + v);
                    std::vector<long long> t(objTriangleCounts.begin() + u, objTriangleCounts.begin() + v);
                    SpatialGrouper local = makeGrouper(ownedCap(u, v));
                    local.bulkLoad(b, t);
                    for (auto& leaf : local.leaves) {
                        for (int& id : leaf.unitIndices) id += u; // local -> global unit id
                        leaf.owner = units[u].objectId;
                        leaves.push_back(std::move(leaf));
                    }
                }
                u = v;
            }
            // single-unit objects are grouped together, separately per batching
            // group (one group, -1, unless RTSJ_GROUP_BY_PREFIX labelled them)
            std::map<int, std::vector<int>> singlesByGroup;
            for (int u : singles) singlesByGroup[models[units[u].objectId].group].push_back(u);
            for (auto& kv : singlesByGroup) {
                const std::vector<int>& members = kv.second;
                std::vector<AABB> b;
                std::vector<long long> t;
                for (int u : members) { b.push_back(objBoxes[u]); t.push_back(objTriangleCounts[u]); }
                SpatialGrouper local = makeGrouper(sharedK);
                local.bulkLoad(b, t);
                for (auto& leaf : local.leaves) {
                    for (int& id : leaf.unitIndices) id = members[id];
                    leaf.group = kv.first;
                    leaves.push_back(std::move(leaf));
                }
            }
            grouper.adoptLeaves(objBoxes, objTriangleCounts, std::move(leaves));
        } else {
            grouper.bulkLoad(objBoxes, objTriangleCounts);
        }
        const int numBatches = (int)grouper.leaves.size();

        int realizedMaxLeafSize = 0;
        for (const auto& leaf : grouper.leaves)
            realizedMaxLeafSize = std::max(realizedMaxLeafSize, (int)leaf.unitIndices.size());
        growSbtCapacityIfNeeded(s, realizedMaxLeafSize);

        if (autoKStarUsed && batchPerObject)
            std::cout << "#spatial join: [buildBatchedGAS] capacities: shared "
                      << (sharedUnits > 0 ? "K*=" + std::to_string(sharedK) : std::string("none"))
                      << ", owned " << (anyOwned ? "K*=" + std::to_string(ownedMin)
                                             + (ownedMax != ownedMin ? ".." + std::to_string(ownedMax) : std::string())
                                             + " (Eq. kstar-own, delta=" + std::to_string(machineConstants().delta) + ")"
                                           : std::string("none")) << std::endl;
        const char* groupModeLabel = autoKStarUsed ? "fixed capacity, auto K*" : "fixed capacity";
        auto tGroupEnd = std::chrono::high_resolution_clock::now();
        std::cout << "#spatial join: [buildBatchedGAS] grouped " << N << " objects into " << numBatches
                  << (batchPerObject ? " per-object" : "")
                  << " batches (" << groupModeLabel
                  << " " << sharedK
                  << ", realized max leaf=" << realizedMaxLeafSize << ") in "
                  << std::chrono::duration<double>(tGroupEnd - tGroupStart).count() << "s" << std::endl;

        // ---- per-batch triangle-count stats ----
        {
            long long totalTriangles = 0;
            long long minBatchTris = -1, maxBatchTris = 0;
            for (int b = 0; b < numBatches; b++) {
                long long batchTris = 0;
                for (int unitId : grouper.leaves[b].unitIndices)
                    batchTris += objTriangleCounts[unitId];
                totalTriangles += batchTris;
                if (minBatchTris < 0 || batchTris < minBatchTris) minBatchTris = batchTris;
                if (batchTris > maxBatchTris) maxBatchTris = batchTris;
            }
            std::cout << "#spatial join: [buildBatchedGAS] totalTriangles=" << totalTriangles
                      << " meanTrisPerBatch=" << (double)totalTriangles / numBatches
                      << " minTrisPerBatch=" << minBatchTris
                      << " maxTrisPerBatch=" << maxBatchTris << std::endl;
        }

        // ---- flat batch-membership tables for the any-hit program ----
        std::vector<int> batchOffset(numBatches);
        std::vector<int> flatUnitIds;
        flatUnitIds.reserve(N);
        for (int b = 0; b < numBatches; b++) {
            batchOffset[b] = (int)flatUnitIds.size();
            for (int unitId : grouper.leaves[b].unitIndices) flatUnitIds.push_back(unitId);
        }
        batchOffsetBuffer.alloc_and_upload(batchOffset);
        {
            // store each slot's parent object id, not its unit id
            std::vector<int> flatParentIds(flatUnitIds.size());
            for (size_t k = 0; k < flatUnitIds.size(); k++) flatParentIds[k] = units[flatUnitIds[k]].objectId;
            flatBatchObjectIdsBuffer.alloc_and_upload(flatParentIds);
        }

        traversables.resize(numBatches);
        gasBuffers.resize(numBatches);

        const int STREAM_POOL_SIZE = std::min(numBatches, 32);
        std::vector<cudaStream_t> streamPool(STREAM_POOL_SIZE);
        for (int s = 0; s < STREAM_POOL_SIZE; s++) CUDA_CHECK(StreamCreate(&streamPool[s]));

        OptixAccelBuildOptions accelOptions = {};
        accelOptions.buildFlags            = OPTIX_BUILD_FLAG_NONE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        accelOptions.motionOptions.numKeys = 1;
        accelOptions.operation             = OPTIX_BUILD_OPERATION_BUILD;

        // Temp/output sizes are per batch: optixAccelComputeMemoryUsage must
        // see all M build inputs of a batch at once. Sizing per unit and
        // building with M inputs overruns the buffers and corrupts memory.
        std::vector<CUDABuffer> tempBuffers(numBatches), outputBuffers(numBatches);
        std::vector<OptixBuildInput> triangleInputs(N);
        std::vector<CUdeviceptr> dVertices(N), dIndices(N);
        std::vector<uint32_t> triangleInputFlags(N, OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL);
        std::vector<OptixAccelBufferSizes> bufferSizes(numBatches);
        std::vector<OptixAccelEmitDesc> emitDescs(numBatches);

        CUDABuffer compactedSizeBuffer;
        compactedSizeBuffer.alloc(numBatches * sizeof(uint64_t));

        auto t0 = std::chrono::high_resolution_clock::now();

        // ---- fill build inputs and compute each batch's buffer sizes
        // (no allocation; that happens per wave below) ----
        for (int b = 0; b < numBatches; b++) {
            const int M = (int)grouper.leaves[b].unitIndices.size();
            const int base = batchOffset[b];
            for (int k = 0; k < M; k++) {
                const int flatIdx = base + k;
                const Unit& unit = units[flatUnitIds[flatIdx]];
                const int objIdx = unit.objectId;

                // a piece is a contiguous triangle range of its object's
                // (reordered) index buffer and shares its vertex buffer
                dVertices[flatIdx] = vertexBuffers[objIdx].d_pointer();
                dIndices[flatIdx]  = indexBuffers[objIdx].d_pointer() + unit.triBegin * sizeof(vec3i);

                triangleInputs[flatIdx] = {};
                triangleInputs[flatIdx].type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
                triangleInputs[flatIdx].triangleArray.vertexFormat        = OPTIX_VERTEX_FORMAT_FLOAT3;
                triangleInputs[flatIdx].triangleArray.vertexStrideInBytes = sizeof(vec3f);
                triangleInputs[flatIdx].triangleArray.numVertices         = (int)models[objIdx].vertex.size();
                triangleInputs[flatIdx].triangleArray.vertexBuffers       = &dVertices[flatIdx];
                triangleInputs[flatIdx].triangleArray.indexFormat         = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
                triangleInputs[flatIdx].triangleArray.indexStrideInBytes  = sizeof(vec3i);
                triangleInputs[flatIdx].triangleArray.numIndexTriplets    = (int)unit.triCount;
                triangleInputs[flatIdx].triangleArray.indexBuffer         = dIndices[flatIdx];
                triangleInputs[flatIdx].triangleArray.flags               = &triangleInputFlags[flatIdx];
                // one SBT record per input: sbtGASIndex 0..M-1 identifies the
                // unit within the batch (read by the any-hit program)
                triangleInputs[flatIdx].triangleArray.numSbtRecords       = 1;
            }

            OPTIX_CHECK(optixAccelComputeMemoryUsage(optixContext, &accelOptions, &triangleInputs[base], M, &bufferSizes[b]));

            emitDescs[b] = {};
            emitDescs[b].type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
            emitDescs[b].result = compactedSizeBuffer.d_pointer() + b * sizeof(uint64_t);
        }
        // ---- device memory per triangle of a GAS rebuild, for inserts ----
        // temp + 2 x output (the uncompacted output and its compacted copy
        // coexist during compaction). Not used by build: inserts turn it into
        // a per-batch triangle cap that fits in free memory
        // (applyMemoryTriangleCap in update.cpp).
        {
            double bytes = 0, tris = 0;
            for (int b = 0; b < numBatches; b++) {
                bytes += (double)bufferSizes[b].tempSizeInBytes + 2.0 * (double)bufferSizes[b].outputSizeInBytes;
                tris += (double)grouper.leaves[b].triangleCount;
            }
            if (tris > 0) s.rebuildBytesPerTriangle = bytes / tris;
        }
        auto t1 = std::chrono::high_resolution_clock::now();

        // ---- build in waves bounded by a memory budget and a call cap ----
        // Memory: allocating every batch's temp+output at once makes the peak
        // scale with the whole set's size (OOM on huge meshes).
        // Call cap: too many un-synchronized accel builds in flight hit a
        // driver limit and slow down drastically (small K, many batches), so
        // the cap grows by slow start and backs off when per-batch time rises.
        size_t freeBytes = 0, totalBytes = 0;
        CUDA_CHECK(MemGetInfo(&freeBytes, &totalBytes));
        const size_t waveMemBudget = freeBytes / 2; // leave headroom for the other set's resident buffers + driver overhead

        // Build peak memory = pool used-memory high-water mark (reset here)
        // minus what was live at reset.
        cudaMemPool_t memPool;
        CUDA_CHECK(DeviceGetDefaultMemPool(&memPool, 0));
        CUDA_SYNC_CHECK();
        uint64_t poolUsedAtStart = 0, zero = 0;
        CUDA_CHECK(MemPoolGetAttribute(memPool, cudaMemPoolAttrUsedMemCurrent, &poolUsedAtStart));
        CUDA_CHECK(MemPoolSetAttribute(memPool, cudaMemPoolAttrUsedMemHigh, &zero));

        // Slow start at STREAM_POOL_SIZE batches per wave; back off when the
        // per-batch GPU time exceeds SLOWDOWN_FACTOR x the best seen.
        const double SLOWDOWN_FACTOR = 3.0;
        int chunkBatchCap = STREAM_POOL_SIZE;
        double bestPerBatchGpuTime = -1.0;
        bool stillGrowing = true;

        double buildIssueSec = 0, buildSyncSec = 0, compactIssueSec = 0, compactSyncSec = 0;
        int numWaves = 0;

        int waveStart = 0;
        while (waveStart < numBatches) {
            // this wave = batches [waveStart, waveEnd); add batches until the
            // batch-count cap or the memory budget is reached
            int waveEnd = waveStart;
            size_t waveBytes = 0;
            while (waveEnd < numBatches && (waveEnd - waveStart) < chunkBatchCap) {
                size_t bBytes = bufferSizes[waveEnd].tempSizeInBytes + bufferSizes[waveEnd].outputSizeInBytes;
                if (waveEnd > waveStart && waveBytes + bBytes > waveMemBudget) break;
                waveBytes += bBytes;
                waveEnd++;
            }
            if (waveEnd == waveStart) waveEnd = waveStart + 1; // always make progress, even if one batch alone exceeds the cap/budget
            numWaves++;

            for (int b = waveStart; b < waveEnd; b++) {
                tempBuffers[b].alloc(bufferSizes[b].tempSizeInBytes);
                outputBuffers[b].alloc(bufferSizes[b].outputSizeInBytes);
            }

            auto wBuildStart = std::chrono::high_resolution_clock::now();
            for (int b = waveStart; b < waveEnd; b++) {
                const int M = (int)grouper.leaves[b].unitIndices.size();
                const int base = batchOffset[b];
                OPTIX_CHECK(optixAccelBuild(optixContext,
                                        streamPool[b % STREAM_POOL_SIZE],
                                        &accelOptions,
                                        &triangleInputs[base],
                                        M,
                                        tempBuffers[b].d_pointer(),
                                        tempBuffers[b].sizeInBytes,
                                        outputBuffers[b].d_pointer(),
                                        outputBuffers[b].sizeInBytes,
                                        &traversables[b],
                                        &emitDescs[b], 1 // one COMPACTED_SIZE per GAS
                                        ));
            }
            auto wBuildIssueEnd = std::chrono::high_resolution_clock::now();
            CUDA_SYNC_CHECK();
            auto wBuildSyncEnd = std::chrono::high_resolution_clock::now();
            buildIssueSec += std::chrono::duration<double>(wBuildIssueEnd - wBuildStart).count();
            buildSyncSec  += std::chrono::duration<double>(wBuildSyncEnd - wBuildIssueEnd).count();

            std::vector<uint64_t> compactedSizes(waveEnd - waveStart);
            CUDA_CHECK(Memcpy((void*)compactedSizes.data(),
                               (void*)(compactedSizeBuffer.d_pointer() + waveStart * sizeof(uint64_t)),
                               (waveEnd - waveStart) * sizeof(uint64_t), cudaMemcpyDeviceToHost));

            auto wCompactStart = std::chrono::high_resolution_clock::now();
            for (int b = waveStart; b < waveEnd; b++) {
                gasBuffers[b].alloc(compactedSizes[b - waveStart]);
                OPTIX_CHECK(optixAccelCompact(optixContext,
                                          streamPool[b % STREAM_POOL_SIZE],
                                          traversables[b],
                                          gasBuffers[b].d_pointer(),
                                          gasBuffers[b].sizeInBytes,
                                          &traversables[b]));
            }
            auto wCompactIssueEnd = std::chrono::high_resolution_clock::now();
            CUDA_SYNC_CHECK();
            auto wCompactSyncEnd = std::chrono::high_resolution_clock::now();
            compactIssueSec += std::chrono::duration<double>(wCompactIssueEnd - wCompactStart).count();
            compactSyncSec  += std::chrono::duration<double>(wCompactSyncEnd - wCompactIssueEnd).count();

            for (int b = waveStart; b < waveEnd; b++) {
                outputBuffers[b].free();
                tempBuffers[b].free();
            }

            // ---- adapt the call cap: double while per-batch time improves,
            // back off to cap/4 and freeze on a SLOWDOWN_FACTOR slowdown ----
            const double gpuFacingTime = std::chrono::duration<double>(wCompactSyncEnd - wBuildStart).count();
            const double perBatchGpuTime = gpuFacingTime / (waveEnd - waveStart);
            if (bestPerBatchGpuTime < 0 || perBatchGpuTime < bestPerBatchGpuTime * 0.95) {
                bestPerBatchGpuTime = (bestPerBatchGpuTime < 0) ? perBatchGpuTime : std::min(bestPerBatchGpuTime, perBatchGpuTime);
                if (stillGrowing) chunkBatchCap = std::min(chunkBatchCap * 2, numBatches);
            } else if (perBatchGpuTime > bestPerBatchGpuTime * SLOWDOWN_FACTOR) {
                const int newCap = std::max(STREAM_POOL_SIZE, chunkBatchCap / 4);
                std::cout << "#spatial join: [buildBatchedGAS] detected " << (perBatchGpuTime / bestPerBatchGpuTime)
                          << "x per-batch slowdown at wave size " << chunkBatchCap
                          << "; backing off to " << newCap << " and freezing" << std::endl;
                chunkBatchCap = newCap;
                stillGrowing = false;
            } else {
                stillGrowing = false;
            }

            waveStart = waveEnd;
        }
        auto t5 = std::chrono::high_resolution_clock::now();
        uint64_t poolUsedHigh = 0;
        CUDA_CHECK(MemPoolGetAttribute(memPool, cudaMemPoolAttrUsedMemHigh, &poolUsedHigh));
        std::cout << "#spatial join: [buildBatchedGAS] " << numWaves << " wave(s) "
                  << "(memory budget " << std::to_string(waveMemBudget / (1024.0*1024.0)) + " MB"
                  << " of " << (freeBytes / (1024.0*1024.0))
                  << " MB free, batch-count cap " << "final " + std::to_string(chunkBatchCap)
                  << "), peak build memory " << ((poolUsedHigh - poolUsedAtStart) / (1024.0*1024.0)) << " MB" << std::endl;

        compactedSizeBuffer.free();
        for (int s = 0; s < STREAM_POOL_SIZE; s++) CUDA_CHECK(StreamDestroy(streamPool[s]));
        auto t6 = std::chrono::high_resolution_clock::now();

        std::cout << "#spatial join: [buildBatchedGAS timing breakdown] N=" << N << " numBatches=" << numBatches
                  << " waves=" << numWaves
                  << " setup=" << std::chrono::duration<double>(t1 - t0).count() << "s"
                  << " buildIssue=" << buildIssueSec << "s"
                  << " buildSync=" << buildSyncSec << "s"
                  << " compactIssue=" << compactIssueSec << "s"
                  << " compactSync=" << compactSyncSec << "s"
                  << " cleanup=" << std::chrono::duration<double>(t6 - t5).count() << "s"
                  << std::endl;
    }

    // Build a compacted IAS with one identity-transform instance per batch
    // GAS; instanceId = batch index, which the any-hit program uses to look
    // up the batch's object ids.
    OptixTraversableHandle SpatialJoinRenderer::buildIAS(const std::vector<OptixTraversableHandle>& traversables, CUDABuffer& iasBuffer)
    {
        std::vector<OptixInstance> instances(traversables.size());

        for (int i = 0; i < traversables.size(); i++) {
            instances[i].instanceId = i;
            instances[i].sbtOffset = 0;
            instances[i].visibilityMask = 255;
            instances[i].flags = OPTIX_INSTANCE_FLAG_NONE;
            instances[i].transform[0] = 1.f; instances[i].transform[1] = 0.f; instances[i].transform[2] = 0.f; instances[i].transform[3] = 0.f;
            instances[i].transform[4] = 0.f; instances[i].transform[5] = 1.f; instances[i].transform[6] = 0.f; instances[i].transform[7] = 0.f;
            instances[i].transform[8] = 0.f; instances[i].transform[9] = 0.f; instances[i].transform[10] = 1.f; instances[i].transform[11] = 0.f;

            instances[i].traversableHandle = traversables[i];
        }

        // Grow-only buffers (1.5x slack), reused across IAS rebuilds: allocating them at
        // the exact size on every rebuild made an insertion that adds a batch pay a fresh
        // device allocation (~0.7 ms), and the compacted IAS of the previous build leaked.
        auto ensure = [](CUDABuffer& b, size_t bytes, size_t& cap) {
            if (b.d_ptr && cap >= bytes) return;
            if (b.d_ptr) b.free();
            cap = std::max<size_t>(bytes + bytes / 2, 256);
            b.alloc(cap);
        };
        CUDABuffer& instanceBuffer = iasInstanceScratch;
        ensure(instanceBuffer, instances.size() * sizeof(OptixInstance), iasInstanceScratchCap);
        if (!instances.empty())
            CUDA_CHECK(MemcpyAsync((void*)instanceBuffer.d_ptr, instances.data(), instances.size() * sizeof(OptixInstance), cudaMemcpyHostToDevice));

        OptixBuildInput instanceInput = {};
        instanceInput.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        instanceInput.instanceArray.instances = instanceBuffer.d_pointer();
        instanceInput.instanceArray.numInstances = (int)instances.size();

        OptixAccelBuildOptions accelOptions = {};
        accelOptions.buildFlags             = OPTIX_BUILD_FLAG_NONE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        accelOptions.motionOptions.numKeys  = 1;
        accelOptions.operation              = OPTIX_BUILD_OPERATION_BUILD;

        OptixAccelBufferSizes iasBufferSizes;
        OPTIX_CHECK(optixAccelComputeMemoryUsage
                (optixContext,
                 &accelOptions,
                 &instanceInput,
                 1,  // num_build_inputs
                 &iasBufferSizes
                 ));

        CUDABuffer& tempBuffer = iasTempScratch;
        ensure(tempBuffer, iasBufferSizes.tempSizeInBytes, iasTempScratchCap);
        CUDABuffer& outputBuffer = iasOutputScratch;
        ensure(outputBuffer, iasBufferSizes.outputSizeInBytes, iasOutputScratchCap);
        CUDABuffer& compactedSizeBuffer = iasSizeScratch;
        ensure(compactedSizeBuffer, sizeof(uint64_t), iasSizeScratchCap);

        OptixAccelEmitDesc emitDesc;
        emitDesc.type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
        emitDesc.result = compactedSizeBuffer.d_pointer();

        OptixTraversableHandle iasHandle;
        OPTIX_CHECK(optixAccelBuild(optixContext,
                                /* stream */0,
                                &accelOptions,
                                &instanceInput,
                                1,  // num_build_inputs
                                tempBuffer.d_pointer(),
                                iasBufferSizes.tempSizeInBytes,

                                outputBuffer.d_pointer(),
                                iasBufferSizes.outputSizeInBytes,

                                &iasHandle,

                                &emitDesc,1
                                ));
        CUDA_SYNC_CHECK();

        uint64_t compactedSize;
        CUDA_CHECK(Memcpy(&compactedSize, (void*)compactedSizeBuffer.d_ptr, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        size_t& cap = iasCapacity[&iasBuffer];
        if (!iasBuffer.d_ptr) cap = 0;   // freed by the caller (empty index)
        ensure(iasBuffer, compactedSize, cap);
        OPTIX_CHECK(optixAccelCompact(optixContext,
                                  /*stream:*/0,
                                  iasHandle,
                                  iasBuffer.d_pointer(),
                                  cap,
                                  &iasHandle));
        CUDA_SYNC_CHECK();
        iasBuffer.sizeInBytes = compactedSize;   // reported IAS size; the capacity is cap

        return iasHandle;

        }

} // namespace rtspatial3d
