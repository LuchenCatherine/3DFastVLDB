// Query path: set-B build or reuse, unit culling (CPU/GPU, kept in sync
// with updates of either side), the join launch and result-pair retrieval.

#include <map>
#include <mutex>
#include <unordered_map>
#include "renderer/SpatialJoinRenderer2.h"
#include <fstream>
#include "partition/partition.h"
#include "edge_dedup/edge_dedup.h"
#include <cstdlib>

#include <algorithm>
#include <unordered_set>
#include <omp.h>

namespace rtspatial3d {

    namespace {
        GpuBox toGpuBox(const AABB& a);
        GpuBvhNode toGpuNode(const BoxBVH::Node& n);
        // live units of a side (removed objects have none left)
        std::vector<int> liveUnits(const JoinSide& s)
        {
            std::vector<int> ids;
            for (const auto& us : s.objectUnits) ids.insert(ids.end(), us.begin(), us.end());
            return ids;
        }
    } // namespace

    // Join set B (query_models) against set A. Builds set B's index unless
    // this is a self join (set B = set A) or reuseQueryCache is set (keep the
    // resident set-B index), then joins the resident sides.
    void SpatialJoinRenderer::query(const std::vector<TriangleMesh> &query_models, bool isSelfJoin, bool reuseQueryCache, const std::string& dumpPairsCsvPath)
    {
        BuildTimes bt;
        if (isSelfJoin) {
            std::cout << "#spatial join: self join detected, reusing set-A GAS+IAS for set B (skipping redundant rebuild)" << std::endl;
        } else if (reuseQueryCache) {
            std::cout << "#spatial join: reusing previously-built set-B GAS+IAS (reuseQueryCache)" << std::endl;
        } else {
            bt = buildSide(sideB, query_models);
            std::cout << "#spatial join: query-side GAS+IAS build took " << bt.total << " seconds" << std::endl;
        }
        joinResident(isSelfJoin, dumpPairsCsvPath, bt);
    }

    // ---- unit culling, the steps of joinResident's cull block ----

    // Step 1: decide whether this query culls (env switches, valid indexes, partitioned objects, enough edges).
    SpatialJoinRenderer::CullPlan SpatialJoinRenderer::decideCull(const JoinSide& A, const JoinSide& B)
    {
        CullPlan plan;
        const bool anyPartitioned = A.partitioned || B.partitioned;
        // RTSJ_CULL_FORCE=1: cull even without partitioned objects or enough
        // edges, and ignore the 80% rule in applyCullToLaunch.
        plan.force = std::getenv("RTSJ_CULL_FORCE") && std::atoi(std::getenv("RTSJ_CULL_FORCE")) != 0;
        // Small joins sit at the fixed launch-cost floor, so dropping rays
        // cannot pay for the cull kernels: only cull above
        // RTSJ_CULL_MIN_EDGES total edges (default 10M).
        const long long cullMinEdges = std::getenv("RTSJ_CULL_MIN_EDGES") ? std::atoll(std::getenv("RTSJ_CULL_MIN_EDGES")) : 10000000LL;
        plan.totalEdges = (long long)A.edgeIndexBuffer.size + (long long)B.edgeIndexBuffer.size;
        const bool bigEnough = plan.totalEdges >= cullMinEdges;
        plan.doCull = cullEnabledFromEnv() && A.cullValid && B.cullValid && ((anyPartitioned && bigEnough) || plan.force);
        plan.onGpu = cullGpuEnabledFromEnv();
        plan.offReason = !cullEnabledFromEnv() ? "RTSJ_CULL=0"
                       : !(A.cullValid && B.cullValid) ? "index invalidated by an incremental update"
                       : !anyPartitioned ? "no partitioned objects, the IAS already tests object boxes"
                       : !bigEnough ? "fewer edges than RTSJ_CULL_MIN_EDGES, the launch is at its fixed floor"
                       : "";
        return plan;
    }

    // Step 2: bring each side's culling index up to date after inserts/removes, and upload it to the GPU if needed.
    void SpatialJoinRenderer::syncCullIndexes(JoinSide& A, JoinSide& B, const CullPlan& plan)
    {
        std::vector<JoinSide*> sides = {&A};
        if (&B != &A) sides.push_back(&B);
        for (JoinSide* sp : sides) {
            JoinSide& s = *sp;
            if (plan.doCull && (s.cullDirty || s.cullPending)) {
                // first culled query after an insert/remove: sync the changed
                // part of the side's culling index, or rebuild it
                auto tRefresh = std::chrono::high_resolution_clock::now();
                const size_t changed = s.cullUpdate.nodes.size() + s.cullUpdate.items.size();
                const bool rebuild = s.cullDirty || !syncCull(s);
                if (rebuild) refreshCull(s);
                std::cout << "#spatial join: cull index " << (rebuild ? "rebuild" : "incremental sync")
                           << " after incremental update (set " << s.label() << (rebuild ? "" : ", " + std::to_string(changed) + " changed nodes/items")
                           << ", tree depth " << s.cullBvh.depth()
                           << ") took " << std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tRefresh).count()
                           << " seconds" << std::endl;
            }
            // not uploaded yet: upload lazily
            if (plan.doCull && plan.onGpu && s.gpuCull.numUnits() != (int)s.units.size())
                uploadGpuCull(s.gpuCull, s.cullBvh, s.unitBoxes, s.unitEdgeRange);
        }
    }

    // Step 3 (GPU, default): one thread per unit tests its box against the other side's BoxBVH; only the totals come back.
    void SpatialJoinRenderer::runCullGpu(JoinSide& A, JoinSide& B, bool isSelfJoin, CullPlan& plan)
    {
        // a prefix sum over kept units' edge counts gives the raygen table,
        // which stays on the GPU (cull_gpu.h)
        int k1 = 0, k2 = 0;
        const long long e1 = A.gpuCull.cull(B.gpuCull, k1);
        const long long e2 = isSelfJoin ? e1 : B.gpuCull.cull(A.gpuCull, k2);
        if (isSelfJoin) k2 = k1;
        plan.keptUnits1 = k1; plan.keptUnits2 = k2;
        plan.liveUnits1 = A.gpuCull.numUnits(); plan.liveUnits2 = B.gpuCull.numUnits();
        plan.prefix1.back() = (int)e1;
        plan.prefix2.back() = (int)e2;
        if (std::getenv("RTSJ_CULL_VERIFY")) verifyGpuCull(A, B);
    }

    // Debug check (RTSJ_CULL_VERIFY): the GPU cull must keep the same edges per unit as the CPU cull.
    void SpatialJoinRenderer::verifyGpuCull(JoinSide& A, JoinSide& B)
    {
        // removed units have empty boxes and edge ranges either way
        auto all = [](const JoinSide& s) { std::vector<int> ids(s.units.size()); for (int u = 0; u < (int)ids.size(); u++) ids[u] = u; return ids; };
        const std::vector<int> idsA = all(A), idsB = all(B);
        const std::vector<char> keepA = cullUnits(A.unitBoxes, idsA, B.cullBvh);
        const std::vector<char> keepB = cullUnits(B.unitBoxes, idsB, A.cullBvh);
        std::vector<int> gA, gB;
        A.gpuCull.downloadCounts(gA);
        B.gpuCull.downloadCounts(gB);
        long long bad = 0;
        for (size_t u = 0; u < idsA.size(); u++)
            bad += gA[u] != (keepA[u] ? (int)(A.unitEdgeRange[u].second - A.unitEdgeRange[u].first) : 0);
        for (size_t u = 0; u < idsB.size(); u++)
            bad += gB[u] != (keepB[u] ? (int)(B.unitEdgeRange[u].second - B.unitEdgeRange[u].first) : 0);
        std::cout << "#spatial join: cull verify (GPU vs CPU): " << bad << " mismatching units" << std::endl;
    }

    // Step 3 (CPU, RTSJ_CULL_GPU=0): test the live units on the host and build the kept-unit tables there.
    void SpatialJoinRenderer::runCullCpu(const JoinSide& A, const JoinSide& B, bool isSelfJoin, CullPlan& plan)
    {
        const std::vector<int> idsA = liveUnits(A);
        const std::vector<int> idsB = isSelfJoin ? idsA : liveUnits(B);
        const std::vector<char> keepA = cullUnits(A.unitBoxes, idsA, B.cullBvh);
        const std::vector<char> keepB = cullUnits(B.unitBoxes, idsB, A.cullBvh);

        // kept units -> (ray-index prefix, first edge id) tables
        auto tables = [](const std::vector<int>& ids, const std::vector<char>& keep,
                         const std::vector<std::pair<size_t, size_t>>& range,
                         std::vector<int>& prefix, std::vector<int>& begin) {
            prefix.assign(1, 0);
            begin.clear();
            for (size_t k = 0; k < ids.size(); k++) {
                const auto& r = range[ids[k]];
                if (!keep[k] || r.second == r.first) continue;
                begin.push_back((int)r.first);
                prefix.push_back(prefix.back() + (int)(r.second - r.first));
            }
        };
        tables(idsA, keepA, A.unitEdgeRange, plan.prefix1, plan.begin1);
        tables(idsB, keepB, B.unitEdgeRange, plan.prefix2, plan.begin2);
        plan.liveUnits1 = (long long)idsA.size(); plan.keptUnits1 = (long long)plan.begin1.size();
        plan.liveUnits2 = (long long)idsB.size(); plan.keptUnits2 = (long long)plan.begin2.size();
    }

    // Step 4 (only when culling): drop a cull that keeps over 80% of edges, then point the launch params at the kept-unit tables.
    void SpatialJoinRenderer::applyCullToLaunch(JoinSide& A, JoinSide& B, CullPlan& plan)
    {
        // Keeping most edges anyway is not worth the per-ray unit lookup in
        // raygen: trace every edge instead.
        if (plan.doCull && !plan.force && (long long)(plan.prefix1.back() + plan.prefix2.back()) > 0.8 * plan.totalEdges) {
            plan.doCull = false;
            plan.offReason = "kept more than 80% of edges";
        }
        if (plan.doCull && plan.onGpu) {
            launchParams.cullPrefix1 = A.gpuCull.devPrefix();
            launchParams.cullBegin1 = A.gpuCull.devBegin();
            launchParams.cullUnits1 = (int)plan.keptUnits1;
            launchParams.cullPrefix2 = B.gpuCull.devPrefix();
            launchParams.cullBegin2 = B.gpuCull.devBegin();
            launchParams.cullUnits2 = (int)plan.keptUnits2;
            launchParams.numUniqueEdges1 = plan.prefix1.back();
            launchParams.numUniqueEdges2 = plan.prefix2.back();
        } else if (plan.doCull) {
            // Grow-only buffers: per-query free/alloc of these was
            // occasionally very slow.
            auto uploadInts = [](CUDABuffer& buf, const std::vector<int>& v) {
                const size_t bytes = std::max<size_t>(1, v.size()) * sizeof(int);
                if (buf.d_ptr == nullptr || buf.sizeInBytes < bytes) {
                    if (buf.d_ptr) buf.free();
                    buf.alloc(bytes + bytes / 2);
                }
                if (!v.empty())
                    CUDA_CHECK(MemcpyAsync((void*)buf.d_ptr, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice));
            };
            uploadInts(cullPrefixBuf1, plan.prefix1);
            uploadInts(cullPrefixBuf2, plan.prefix2);
            uploadInts(cullBeginBuf1, plan.begin1);
            uploadInts(cullBeginBuf2, plan.begin2);
            launchParams.cullPrefix1 = (int*)cullPrefixBuf1.d_pointer();
            launchParams.cullBegin1 = (int*)cullBeginBuf1.d_pointer();
            launchParams.cullUnits1 = (int)plan.begin1.size();
            launchParams.cullPrefix2 = (int*)cullPrefixBuf2.d_pointer();
            launchParams.cullBegin2 = (int*)cullBeginBuf2.d_pointer();
            launchParams.cullUnits2 = (int)plan.begin2.size();
            launchParams.numUniqueEdges1 = plan.prefix1.back();
            launchParams.numUniqueEdges2 = plan.prefix2.back();
        }
    }

    // Prints the cull line of the log: kept units and edges per side, or why culling is off.
    void SpatialJoinRenderer::logCull(const JoinSide& A, const JoinSide& B, const CullPlan& plan, double seconds)
    {
        if (plan.doCull)
            std::cout << "#spatial join: cull (" << (plan.onGpu ? "GPU" : "CPU") << "): kept " << plan.keptUnits1 << "/" << plan.liveUnits1 << " set-A units ("
                       << launchParams.numUniqueEdges1 << "/" << A.edgeIndexBuffer.size << " edges), "
                       << plan.keptUnits2 << "/" << plan.liveUnits2 << " set-B units (" << launchParams.numUniqueEdges2
                       << "/" << B.edgeIndexBuffer.size << " edges), took " << seconds << " seconds" << std::endl;
        else
            std::cout << "#spatial join: cull: off (" << plan.offReason << "), tracing all edges" << std::endl;
    }

    // Trace the edges of each set against the other set's IAS and collect
    // unique (A, B) object pairs. bt: set B's build in this query, if any.
    void SpatialJoinRenderer::joinResident(bool isSelfJoin, const std::string& dumpPairsCsvPath, const BuildTimes& bt)
    {
        typedef std::chrono::high_resolution_clock Clock;
        auto t1 = Clock::now();
        JoinSide& A = sideA;
        JoinSide& B = isSelfJoin ? sideA : sideB;

        launchParams.vertexBuffer1 = (vec3f*)A.mergedVertexBuffer.d_pointer();
        launchParams.numVertices1 = A.mergedVertexBuffer.size;
        launchParams.numMeshes1 = A.numLive;
        launchParams.traversable1 = A.ias;
        launchParams.batchOffset1 = (int*)A.batchOffsetBuffer.d_pointer();
        launchParams.flatBatchObjectIds1 = (int*)A.flatBatchObjectIdsBuffer.d_pointer();
        launchParams.edgeIndexBuffer1 = (vec2i*)A.edgeIndexBuffer.d_pointer();
        launchParams.edgeToMeshId1 = (int*)A.edgeToMeshIdBuffer.d_pointer();
        launchParams.numUniqueEdges1 = (int)A.edgeIndexBuffer.size;

        launchParams.vertexBuffer2 = (vec3f*)B.mergedVertexBuffer.d_pointer();
        launchParams.numVertices2 = B.mergedVertexBuffer.size;
        launchParams.numMeshes2 = B.numLive;
        launchParams.traversable2 = B.ias;
        launchParams.batchOffset2 = (int*)B.batchOffsetBuffer.d_pointer();
        launchParams.flatBatchObjectIds2 = (int*)B.flatBatchObjectIdsBuffer.d_pointer();
        launchParams.edgeIndexBuffer2 = (vec2i*)B.edgeIndexBuffer.d_pointer();
        launchParams.edgeToMeshId2 = (int*)B.edgeToMeshIdBuffer.d_pointer();
        launchParams.numUniqueEdges2 = (int)B.edgeIndexBuffer.size;

        // ---- exact shared-vertex contacts (touch.h): computed once per
        // (set A, set B) and cached; insert/remove keep them up to date ----
        std::chrono::duration<double> touchDuration(bt.touch);
        if (touchEnabledFromEnv() && (!touchPairsValid || touchPairsSelf != isSelfJoin)) {
            auto tTouchStart = Clock::now();
            if (A.touchIndexValid && B.touchIndexValid) {
                touchPairs = sharedVertexPairs(A.touchIndex, B.touchIndex, isSelfJoin);
                // drop objects removed since the indexes were built
                touchPairs.erase(std::remove_if(touchPairs.begin(), touchPairs.end(), [&](const std::pair<int, int>& p) {
                    return A.objectUnits[p.first].empty() || B.objectUnits[p.second].empty();
                }), touchPairs.end());
                touchPairsValid = true;
                touchPairsSelf = isSelfJoin;
            }
            touchDuration += Clock::now() - tTouchStart;
            std::cout << "#spatial join: touch: " << touchPairs.size() << " object pairs share an exact vertex, took "
                       << touchDuration.count() << " seconds" << std::endl;
        }

        // ---- unit culling (cull.h): trace only edges of units whose box
        // overlaps the other side's culling index ----
        auto tCullStart = Clock::now();
        // launchParams persists across queries: clear the previous query's
        // cull tables, so raygen traces every edge unless this query culls
        launchParams.cullPrefix1 = launchParams.cullBegin1 = nullptr;
        launchParams.cullPrefix2 = launchParams.cullBegin2 = nullptr;
        launchParams.cullUnits1 = launchParams.cullUnits2 = 0;
        CullPlan cull = decideCull(A, B);
        syncCullIndexes(A, B, cull);
        if (cull.doCull && cull.onGpu) runCullGpu(A, B, isSelfJoin, cull);
        else if (cull.doCull) runCullCpu(A, B, isSelfJoin, cull);
        if (cull.doCull) applyCullToLaunch(A, B, cull);
        std::chrono::duration<double> cullDuration = Clock::now() - tCullStart;
        logCull(A, B, cull, cullDuration.count());

        // Result table alloc + reset and the launch-params upload; synced so
        // the reset is not absorbed into the launch time below.
        auto tSetupStart = Clock::now();
        allocResultPairs();

        launchParamsBuffer.alloc(sizeof(launchParams));
        launchParamsBuffer.upload(&launchParams,1);
        CUDA_SYNC_CHECK();
        std::chrono::duration<double> setupDuration = Clock::now() - tSetupStart;

        auto tLaunchStart = Clock::now();
        OPTIX_CHECK(optixLaunch(
            pipeline,stream,
            launchParamsBuffer.d_pointer(),
            launchParamsBuffer.sizeInBytes,
            &sbt,
            launchParams.dimension_x,
            1,
            1
            ));


        CUDA_SYNC_CHECK();
        auto tLaunchEnd = Clock::now();
        std::chrono::duration<double> launchDuration = tLaunchEnd - tLaunchStart;
        std::cout << "#spatial join: PURE optixLaunch (ray tracing kernel only) took " << launchDuration.count() << " seconds" << std::endl;

        auto tDownloadStart = Clock::now();
        std::vector<std::pair<int,int>> pairs = retrieveAndFreeResultPairs();
        if (touchEnabledFromEnv() && touchPairsValid && !touchPairs.empty()) {
            // add shared-vertex contacts the edge rays could not see
            std::unordered_set<unsigned long long> have;
            have.reserve(pairs.size() * 2 + 16);
            auto key = [](int a, int b) { return ((unsigned long long)(unsigned)a << 32) | (unsigned)b; };
            for (const auto& p : pairs) have.insert(key(p.first, p.second));
            size_t added = 0;
            for (const auto& p : touchPairs)
                if (have.insert(key(p.first, p.second)).second) { pairs.push_back(p); added++; }
            std::cout << "#spatial join: touch: added " << added << " pairs not found by ray tracing" << std::endl;
        }
        auto tDownloadEnd = Clock::now();
        std::chrono::duration<double> downloadDuration = tDownloadEnd - tDownloadStart;
        std::cout << "#spatial join: download (D2H transfer of result buffer) took " << downloadDuration.count() << " seconds" << std::endl;

        auto tPostprocessStart = Clock::now();
        long long numPairs = (long long)pairs.size();
        auto tPostprocessEnd = Clock::now();
        std::chrono::duration<double> postprocessDuration = tPostprocessEnd - tPostprocessStart;
        std::cout << "#spatial join: postprocess (CPU: count result pairs) took " << postprocessDuration.count() << " seconds" << std::endl;

        // the query's wall clock includes set B's build, if it ran
        const double total = bt.total + std::chrono::duration<double>(Clock::now() - t1).count();

        printf("n_models: %d, n_query_models: %d\n", A.numLive, B.numLive);
        std::cout << "#spatial join: found " << numPairs << " intersecting pairs out of "
                   << (long long)A.numLive * B.numLive << " candidate pairs" << std::endl;

        // diagonal (i==j) pairs are meaningful only for a self join
        if (isSelfJoin) {
            long long numDiagonal = 0;
            for (const auto& p : pairs) {
                if (p.first == p.second) numDiagonal++;
            }
            std::cout << "#spatial join: of which " << numDiagonal << " are diagonal (self, i==j) pairs, "
                       << (numPairs - numDiagonal) << " are off-diagonal (distinct-object) pairs" << std::endl;
        }

        std::cout << "#spatial join: N:M query took " << total << " seconds" << std::endl;
        std::cout << "#spatial join: query breakdown -- cull: " << cullDuration.count()
                   << "s, partition: " << bt.partition
                   << "s, upload: " << bt.upload
                   << "s, merge: " << bt.merge
                   << "s, edge-dedup: " << bt.edgeDedup
                   << "s, touch: " << touchDuration.count()
                   << "s, accel-build: " << bt.accelBuild
                   << "s, result-setup: " << setupDuration.count()
                   << "s, compute (optixLaunch): " << launchDuration.count()
                   << "s, download: " << downloadDuration.count()
                   << "s, postprocess: " << postprocessDuration.count()
                   << "s, TOTAL: " << total << "s" << std::endl;

        // optional CSV dump of matched pairs by name, for cross-checking;
        // skipped (no file) if either side has fewer names than object ids
        if (!dumpPairsCsvPath.empty() &&
            (int)A.names.size() >= A.numObjectIds() && (int)B.names.size() >= B.numObjectIds()) {
            std::ofstream csv(dumpPairsCsvPath);
            csv << "a_name,b_name\n";
            for (const auto& p : pairs) {
                csv << A.names[p.first] << "," << B.names[p.second] << "\n";
            }
            csv.close();
            std::cout << "#spatial join: dumped matched pairs to " << dumpPairsCsvPath << std::endl;
        }
    }

    namespace {
        GpuBox toGpuBox(const AABB& a)
        {
            GpuBox g;
            for (int d = 0; d < 3; d++) { g.lo[d] = a.minC[d]; g.hi[d] = a.maxC[d]; }
            return g;
        }
        GpuBvhNode toGpuNode(const BoxBVH::Node& n)
        {
            GpuBvhNode g;
            g.box = toGpuBox(n.box);
            g.left = n.left; g.right = n.right;
            g.first = n.first; g.count = n.count;
            return g;
        }
    } // namespace

    // Rebuild a side's culling BoxBVH over its live units and re-upload it.
    void SpatialJoinRenderer::refreshCull(JoinSide& s)
    {
        std::vector<int> ids; // live units only (removed objects have none left)
        for (const auto& us : s.objectUnits) ids.insert(ids.end(), us.begin(), us.end());
        s.cullBvh.build(s.unitBoxes, ids);
        // removed units keep their slot with an empty edge range: never traced
        uploadGpuCull(s.gpuCull, s.cullBvh, s.unitBoxes, s.unitEdgeRange);
        s.cullDirty = false;
        s.cullPending = false;
        s.cullUpdate = BoxBVH::Update();
        s.cullFirstNewUnit = -1;
    }

    // Insert units into a side's culling BVH (synced to the GPU lazily at the
    // next culled query); falls back to a full rebuild if marked dirty.
    void SpatialJoinRenderer::cullInsertUnits(JoinSide& s, const std::vector<int>& unitIds)
    {
        if (!s.cullValid || s.cullDirty) { s.cullDirty = true; return; }
        std::vector<AABB> boxes;
        for (int u : unitIds) boxes.push_back(s.unitBoxes[u]);
        if (s.cullFirstNewUnit < 0 && !unitIds.empty()) s.cullFirstNewUnit = unitIds.front();
        s.cullBvh.insert(boxes, unitIds, s.cullUpdate);
        s.cullPending = true;
        if (s.cullBvh.needsRebuild()) s.cullDirty = true;
    }

    // Remove an object's units from a side's culling BVH (lazy GPU sync).
    void SpatialJoinRenderer::cullRemoveObject(JoinSide& s, int id)
    {
        if (!s.cullValid || s.cullDirty) { s.cullDirty = true; return; }
        for (int u : s.objectUnits[id]) s.cullBvh.remove(u, s.cullUpdate);
        s.cullPending = true;
        if (s.cullBvh.needsRebuild()) s.cullDirty = true;
    }

    // Uploads what insert/remove changed since the last sync; false if the
    // GPU copy cannot be patched (outgrew its reserve, or out of step).
    bool SpatialJoinRenderer::syncCull(JoinSide& s)
    {
        const auto& N = s.cullBvh.nodeArray();
        const auto& I = s.cullBvh.itemArray();
        std::vector<std::pair<int, GpuBvhNode>> ne;
        std::vector<std::pair<int, GpuBox>> ie;
        // More than 64 runs of changed indices: copy the whole span instead
        // of one copy per run.
        auto span = [](const std::vector<int>& idx, std::vector<int>& out) {
            out = idx;
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
            size_t runs = out.empty() ? 0 : 1;
            for (size_t i = 1; i < out.size(); i++) runs += out[i] != out[i - 1] + 1;
            if (runs <= 64) return;
            const int lo = out.front(), hi = out.back();
            out.resize(hi - lo + 1);
            for (int k = lo; k <= hi; k++) out[k - lo] = k;
        };
        std::vector<int> nodeIdx, itemIdx;
        span(s.cullUpdate.nodes, nodeIdx);
        span(s.cullUpdate.items, itemIdx);
        for (int k : nodeIdx) ne.push_back({k, toGpuNode(N[k])});
        for (int k : itemIdx) ie.push_back({k, toGpuBox(I[k])});
        if (!s.gpuCull.updateTree((int)N.size(), (int)I.size(), ne, ie)) return false;
        const int first = s.cullFirstNewUnit < 0 ? (int)s.units.size() : s.cullFirstNewUnit;
        if (first != s.gpuCull.numUnits()) return false;
        std::vector<GpuBox> newBoxes;
        for (int u = first; u < (int)s.units.size(); u++) newBoxes.push_back(toGpuBox(s.unitBoxes[u]));
        std::vector<int> begin(s.unitEdgeRange.size()), count(s.unitEdgeRange.size());
        for (size_t u = 0; u < s.unitEdgeRange.size(); u++) {
            begin[u] = (int)s.unitEdgeRange[u].first;
            count[u] = (int)(s.unitEdgeRange[u].second - s.unitEdgeRange[u].first);
        }
        if (!s.gpuCull.updateUnits(first, newBoxes, begin, count)) return false;
        s.cullPending = false;
        s.cullUpdate = BoxBVH::Update();
        s.cullFirstNewUnit = -1;
        return true;
    }

    // Upload a full culling index (BVH nodes, items, unit boxes and edge
    // ranges) to the GPU.
    void SpatialJoinRenderer::uploadGpuCull(GpuCullSide& side, const BoxBVH& bvh, const std::vector<AABB>& unitBoxes,
                                            const std::vector<std::pair<size_t, size_t>>& edgeRange)
    {
        std::vector<GpuBvhNode> nodes(bvh.nodeArray().size());
        for (size_t i = 0; i < nodes.size(); i++) nodes[i] = toGpuNode(bvh.nodeArray()[i]);
        std::vector<GpuBox> items(bvh.itemArray().size()), boxes(unitBoxes.size());
        for (size_t i = 0; i < items.size(); i++) items[i] = toGpuBox(bvh.itemArray()[i]);
        for (size_t i = 0; i < boxes.size(); i++) boxes[i] = toGpuBox(unitBoxes[i]);
        std::vector<int> begin(edgeRange.size()), count(edgeRange.size());
        for (size_t i = 0; i < edgeRange.size(); i++) {
            begin[i] = (int)edgeRange[i].first;
            count[i] = (int)(edgeRange[i].second - edgeRange[i].first);
        }
        side.upload(nodes, items, boxes, begin, count);
    }

    // Allocate and reset the device result hash table and the compact
    // unique-pair list the any-hit program appends to.
    void SpatialJoinRenderer::allocResultPairs()
    {
        resultHashTableBuffer.free();
        compactResultsBuffer.free();
        compactCountBuffer.free();

        resultHashTableBuffer.alloc(RESULT_HASH_TABLE_SIZE * sizeof(unsigned long long));
        // empty slot sentinel is ~0ULL, so a 0xFF memset initializes the table
        CUDA_CHECK(MemsetAsync(resultHashTableBuffer.d_ptr, 0xFF, resultHashTableBuffer.sizeInBytes, 0));

        // unique entries never exceed the slot count, so this size suffices
        compactResultsBuffer.alloc(RESULT_HASH_TABLE_SIZE * sizeof(ResultKey));
        compactCountBuffer.alloc(sizeof(unsigned int));
        CUDA_CHECK(MemsetAsync(compactCountBuffer.d_ptr, 0, compactCountBuffer.sizeInBytes, 0));

        launchParams.hashTable      = (unsigned long long*)resultHashTableBuffer.d_pointer();
        launchParams.hashTableSize  = RESULT_HASH_TABLE_SIZE;
        launchParams.compactResults = (ResultKey*)compactResultsBuffer.d_pointer();
        launchParams.compactCount   = (unsigned int*)compactCountBuffer.d_pointer();
        launchParams.compactCapacity = (unsigned int)RESULT_HASH_TABLE_SIZE;
    }

    // Download the unique pairs (already deduplicated and compacted during
    // the launch by recordResultPair in devicePrograms2.cu) and free the
    // result buffers and launchParamsBuffer.
    std::vector<std::pair<int,int>> SpatialJoinRenderer::retrieveAndFreeResultPairs()
    {
        auto tCountStart = std::chrono::high_resolution_clock::now();
        unsigned int rawCount = 0;
        compactCountBuffer.download(&rawCount, 1);
        auto tCountEnd = std::chrono::high_resolution_clock::now();

        unsigned int numPairs = std::min(rawCount, (unsigned int)RESULT_HASH_TABLE_SIZE);

        auto tDlStart = std::chrono::high_resolution_clock::now();
        std::vector<ResultKey> h_keys(numPairs);
        if (numPairs > 0) compactResultsBuffer.download(h_keys.data(), numPairs);
        auto tDlEnd = std::chrono::high_resolution_clock::now();

        resultHashTableBuffer.free();
        compactResultsBuffer.free();
        compactCountBuffer.free();
        launchParamsBuffer.free();

        if (rawCount >= (unsigned int)(RESULT_HASH_TABLE_SIZE * RESULT_HASH_LOAD_FACTOR * 1.5)) {
            std::cout << "#spatial join: WARNING hash table is filling up (" << rawCount << "/"
                       << RESULT_HASH_TABLE_SIZE << " slots) -- probe sequences may be degrading or "
                       << "inserts may be silently dropping; raise RTSJ_EXPECTED_UNIQUE_PAIRS and rerun" << std::endl;
        }

        std::vector<std::pair<int,int>> pairs(numPairs);
        for (unsigned int i = 0; i < numPairs; i++) {
            pairs[i] = { resultKeyMesh1(h_keys[i]), resultKeyMesh2(h_keys[i]) };
        }
        auto tConvertEnd = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> countDuration = tCountEnd - tCountStart;
        std::chrono::duration<double> dlDuration = tDlEnd - tDlStart;
        std::chrono::duration<double> convertDuration = tConvertEnd - tDlEnd;
        std::cout << "#spatial join: retrieveAndFreeResultPairs breakdown -- "
                   << "unique pairs: " << pairs.size()
                   << " (hash table " << RESULT_HASH_TABLE_SIZE << " slots), "
                   << "count D2H: " << countDuration.count()
                   << "s, results D2H: " << dlDuration.count()
                   << "s, pack pairs: " << convertDuration.count() << "s" << std::endl;

        return pairs;
    }

} // namespace rtspatial3d
