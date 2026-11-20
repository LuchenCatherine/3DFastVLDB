// Ray-side buffers: per-object uploads, merged vertex/index buffers, unique
// edge extraction, and their in-place append/compaction on insert/remove.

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

    // Edge dedup (uniqueEdges() in edge_dedup.cpp) keys edges by their
    // unordered vertex-index pair. Unwelded duplicate-position vertices
    // under-deduplicate, which costs time but not correctness.

    // Append one object to a set's merged vertex/index/edge buffers (used by
    // the query kernels); the k=1 case of appendObjects().
    void SpatialJoinRenderer::appendObject(Set set, const TriangleMesh& newModel, int newMeshId)
    {
        appendObjects(set, {&newModel}, newMeshId);
    }

    // Append objects firstMeshId, firstMeshId+1, ... to a set's merged
    // buffers. Each object is partitioned and its edges extracted on the host
    // (in parallel across objects), the buffers grow at most once, and all
    // objects go up in one copy per buffer. The partitions are kept in
    // pendingInserts for the following stageObject() calls.
    void SpatialJoinRenderer::appendObjects(Set set, const std::vector<const TriangleMesh*>& models, int firstMeshId)
    {
        JoinSide& s = side(set);
        const size_t n = models.size();
        if (n == 0) return;
        const size_t oldNumVertices = s.mergedVertexBuffer.size;
        const size_t oldNumTriangles = s.mergedIndexBuffer.size;
        const size_t oldNumEdges = s.edgeIndexBuffer.size;

        // per-object offsets into the appended vertex and triangle ranges
        std::vector<size_t> vOff(n + 1, 0), tOff(n + 1, 0);
        for (size_t i = 0; i < n; i++) {
            vOff[i + 1] = vOff[i] + models[i]->vertex.size();
            tOff[i + 1] = tOff[i] + models[i]->index.size();
        }

        // ---- host: partition and extract unique edges per object. Edges never
        // cross objects, and each unit's edges stay contiguous so culling stays
        // valid. ----
        std::vector<JoinSide::PendingInsert> pend(n);
        std::vector<std::vector<vec2i>> edges(n);
        std::vector<std::vector<size_t>> segEdges(n);
        const long long minTris = partitionMinTrisFromEnv();
        const int pieceTris = pieceTrisFromEnv();
        auto prepare = [&](size_t i) {
            const TriangleMesh& m = *models[i];
            auto tPart = std::chrono::high_resolution_clock::now();
            pend[i].objId = firstMeshId + (int)i;
            pend[i].units = partitionObject(m, pend[i].objId, minTris, pieceTris, pend[i].pieceOrderedIndex);
            pend[i].partitionSeconds = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tPart).count();
            const std::vector<vec3i>& edgeTris = pend[i].pieceOrderedIndex.empty() ? m.index : pend[i].pieceOrderedIndex;
            std::vector<size_t> segStart;
            for (const Unit& u : pend[i].units) segStart.push_back(u.triBegin);
            uniqueEdges(edgeTris.data(), m.index.size(), (int)(oldNumVertices + vOff[i]), edges[i], &segStart, &segEdges[i]); // edge_dedup.h
        };
        // one object per thread, as the build's partitionLargeObjects(). A single
        // object is prepared outside any parallel region (even an if(false) one),
        // which keeps the inner parallelism of partitioning and edge extraction.
        if (n == 1) prepare(0);
        else {
            #pragma omp parallel for schedule(dynamic, 1)
            for (long i = 0; i < (long)n; i++) prepare(i);
        }

        std::vector<size_t> eOff(n + 1, 0);
        for (size_t i = 0; i < n; i++) eOff[i + 1] = eOff[i] + edges[i].size();
        const size_t newTotalVertices = oldNumVertices + vOff[n];
        const size_t newTotalTriangles = oldNumTriangles + tOff[n];
        const size_t newTotalEdges = oldNumEdges + eOff[n];

        // ---- grow the buffers once. Amortized geometric growth, so a typical
        // insert only writes its own tail slice. Factor 1.25 rather than 2: old
        // and grown buffers coexist during the copy, and doubling GB-scale
        // buffers can exhaust the GPU. ----
        auto grownCapacity = [](size_t needed, size_t capacity) {
            return std::max(needed, capacity + capacity / 4);
        };
        auto grow = [](CUDABuffer& buf, size_t used, size_t newCapacity, size_t elemBytes) {
            CUDABuffer grown;
            grown.alloc(newCapacity * elemBytes);
            if (used > 0)
                CUDA_CHECK(Memcpy((void*)grown.d_pointer(), (void*)buf.d_pointer(), used * elemBytes, cudaMemcpyDeviceToDevice));
            buf.free();
            buf = grown;
        };
        if (newTotalVertices > s.mergedVertexCapacity) {
            s.mergedVertexCapacity = grownCapacity(newTotalVertices, s.mergedVertexCapacity);
            grow(s.mergedVertexBuffer, oldNumVertices, s.mergedVertexCapacity, sizeof(vec3f));
        }
        if (newTotalTriangles > s.mergedTriangleCapacity) {
            s.mergedTriangleCapacity = grownCapacity(newTotalTriangles, s.mergedTriangleCapacity);
            grow(s.mergedIndexBuffer, oldNumTriangles, s.mergedTriangleCapacity, sizeof(vec3i));
            grow(s.triangleToMeshIdBuffer, oldNumTriangles, s.mergedTriangleCapacity, sizeof(int));
        }
        if (newTotalEdges > s.edgeCapacity) {
            s.edgeCapacity = grownCapacity(newTotalEdges, s.edgeCapacity);
            grow(s.edgeIndexBuffer, oldNumEdges, s.edgeCapacity, sizeof(vec2i));
            grow(s.edgeToMeshIdBuffer, oldNumEdges, s.edgeCapacity, sizeof(int));
        }

        // ---- host: gather all objects' tails, indices re-based into the
        // appended vertex range, then one upload per buffer ----
        std::vector<vec3f> verts(vOff[n]);
        std::vector<vec3i> tris(tOff[n]);
        std::vector<int> triMesh(tOff[n]);
        std::vector<vec2i> allEdges(eOff[n]);
        std::vector<int> edgeMesh(eOff[n]);
        #pragma omp parallel for schedule(dynamic, 16) if (n > 1)
        for (long i = 0; i < (long)n; i++) {
            const TriangleMesh& m = *models[i];
            const int base = (int)(oldNumVertices + vOff[i]);
            const int meshId = firstMeshId + (int)i;
            std::copy(m.vertex.begin(), m.vertex.end(), verts.begin() + vOff[i]);
            for (size_t t = 0; t < m.index.size(); t++) {
                tris[tOff[i] + t] = vec3i(m.index[t].x + base, m.index[t].y + base, m.index[t].z + base);
                triMesh[tOff[i] + t] = meshId;
            }
            std::copy(edges[i].begin(), edges[i].end(), allEdges.begin() + eOff[i]);
            std::fill(edgeMesh.begin() + eOff[i], edgeMesh.begin() + eOff[i + 1], meshId);
        }
        auto upload = [](CUDABuffer& buf, size_t at, const void* src, size_t bytes) {
            if (bytes) CUDA_CHECK(Memcpy((void*)(buf.d_pointer() + at), src, bytes, cudaMemcpyHostToDevice));
        };
        upload(s.mergedVertexBuffer, oldNumVertices * sizeof(vec3f), verts.data(), verts.size() * sizeof(vec3f));
        upload(s.mergedIndexBuffer, oldNumTriangles * sizeof(vec3i), tris.data(), tris.size() * sizeof(vec3i));
        upload(s.triangleToMeshIdBuffer, oldNumTriangles * sizeof(int), triMesh.data(), triMesh.size() * sizeof(int));
        upload(s.edgeIndexBuffer, oldNumEdges * sizeof(vec2i), allEdges.data(), allEdges.size() * sizeof(vec2i));
        upload(s.edgeToMeshIdBuffer, oldNumEdges * sizeof(int), edgeMesh.data(), edgeMesh.size() * sizeof(int));
        s.mergedVertexBuffer.size = newTotalVertices;
        s.mergedIndexBuffer.size = newTotalTriangles;
        s.triangleToMeshIdBuffer.size = newTotalTriangles;
        s.edgeIndexBuffer.size = newTotalEdges;
        s.edgeToMeshIdBuffer.size = newTotalEdges;

        for (size_t i = 0; i < n; i++) {
            s.objTriangleRange.emplace_back(oldNumTriangles + tOff[i], oldNumTriangles + tOff[i + 1]);
            s.objEdgeRange.emplace_back(oldNumEdges + eOff[i], oldNumEdges + eOff[i + 1]);
            size_t e = oldNumEdges + eOff[i];
            for (size_t c : segEdges[i]) { pend[i].unitEdgeRange.push_back({e, e + c}); e += c; }
            s.pendingInserts[pend[i].objId] = std::move(pend[i]);
        }
    }

    // Grow the transient scratch buffers to at least the given byte sizes
    // (never shrinks; old contents are not preserved).
    void SpatialJoinRenderer::ensureScratchCapacity(size_t bytesIdx, size_t bytesMid)
    {
        if (bytesIdx > scratchIdxCapacityBytes) {
            scratchIdx.free();
            scratchIdx.alloc(bytesIdx);
            scratchIdxCapacityBytes = bytesIdx;
        }
        if (bytesMid > scratchMidCapacityBytes) {
            scratchMid.free();
            scratchMid.alloc(bytesMid);
            scratchMidCapacityBytes = bytesMid;
        }
    }

    // Remove [rangeStart, rangeEnd) from an (index, meshId) buffer pair by
    // shifting the suffix left on the GPU. The suffix is bounced through
    // scratchIdx/scratchMid because device-to-device cudaMemcpy may not overlap.
    // Returns the new element count.
    template <typename IdxT, typename MidT>
    size_t SpatialJoinRenderer::shiftBufferTailLeft(CUDABuffer& idxBuf, CUDABuffer& midBuf,
                                                     size_t oldSize, size_t rangeStart, size_t rangeEnd)
    {
        const size_t removedCount = rangeEnd - rangeStart;
        const size_t suffixCount = oldSize - rangeEnd;
        if (suffixCount > 0) {
            ensureScratchCapacity(suffixCount * sizeof(IdxT), suffixCount * sizeof(MidT));
            CUDA_CHECK(Memcpy((void*)scratchIdx.d_pointer(), (void*)(idxBuf.d_pointer() + rangeEnd * sizeof(IdxT)),
                               suffixCount * sizeof(IdxT), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(Memcpy((void*)scratchMid.d_pointer(), (void*)(midBuf.d_pointer() + rangeEnd * sizeof(MidT)),
                               suffixCount * sizeof(MidT), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(Memcpy((void*)(idxBuf.d_pointer() + rangeStart * sizeof(IdxT)), (void*)scratchIdx.d_pointer(),
                               suffixCount * sizeof(IdxT), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(Memcpy((void*)(midBuf.d_pointer() + rangeStart * sizeof(MidT)), (void*)scratchMid.d_pointer(),
                               suffixCount * sizeof(MidT), cudaMemcpyDeviceToDevice));
        }
        const size_t newSize = oldSize - removedCount;
        idxBuf.size = newSize;
        midBuf.size = newSize;
        return newSize;
    }

    // Remove several ranges at once from an (index, meshId) buffer pair by
    // gathering the kept spans into scratch and copying back. removedRanges
    // must be sorted and non-overlapping. Returns the new element count.
    template <typename IdxT, typename MidT>
    size_t SpatialJoinRenderer::compactBufferMulti(CUDABuffer& idxBuf, CUDABuffer& midBuf, size_t oldSize,
                                                    const std::vector<std::pair<size_t,size_t>>& removedRanges)
    {
        size_t totalRemoved = 0;
        for (const auto& r : removedRanges) totalRemoved += (r.second - r.first);
        const size_t newSize = oldSize - totalRemoved;
        if (newSize > 0) {
            ensureScratchCapacity(newSize * sizeof(IdxT), newSize * sizeof(MidT));
            size_t readPos = 0, writePos = 0;
            for (const auto& r : removedRanges) {
                const size_t keepCount = r.first - readPos; // gap before this removed range
                if (keepCount > 0) {
                    CUDA_CHECK(Memcpy((void*)(scratchIdx.d_pointer() + writePos * sizeof(IdxT)),
                                       (void*)(idxBuf.d_pointer() + readPos * sizeof(IdxT)),
                                       keepCount * sizeof(IdxT), cudaMemcpyDeviceToDevice));
                    CUDA_CHECK(Memcpy((void*)(scratchMid.d_pointer() + writePos * sizeof(MidT)),
                                       (void*)(midBuf.d_pointer() + readPos * sizeof(MidT)),
                                       keepCount * sizeof(MidT), cudaMemcpyDeviceToDevice));
                    writePos += keepCount;
                }
                readPos = r.second; // skip the removed range itself
            }
            const size_t tailCount = oldSize - readPos; // final gap after the last removed range
            if (tailCount > 0) {
                CUDA_CHECK(Memcpy((void*)(scratchIdx.d_pointer() + writePos * sizeof(IdxT)),
                                   (void*)(idxBuf.d_pointer() + readPos * sizeof(IdxT)),
                                   tailCount * sizeof(IdxT), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(Memcpy((void*)(scratchMid.d_pointer() + writePos * sizeof(MidT)),
                                   (void*)(midBuf.d_pointer() + readPos * sizeof(MidT)),
                                   tailCount * sizeof(MidT), cudaMemcpyDeviceToDevice));
            }
            // copy the compacted result back
            CUDA_CHECK(Memcpy((void*)idxBuf.d_pointer(), (void*)scratchIdx.d_pointer(),
                               newSize * sizeof(IdxT), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(Memcpy((void*)midBuf.d_pointer(), (void*)scratchMid.d_pointer(),
                               newSize * sizeof(MidT), cudaMemcpyDeviceToDevice));
        }
        idxBuf.size = newSize;
        midBuf.size = newSize;
        return newSize;
    }

    // Compact several objects out of the merged triangle and edge buffers
    // and shift the surviving objects' and units' recorded ranges.
    void SpatialJoinRenderer::removeObjectsFromMergedBuffer(JoinSide& s, const std::vector<int>& objIndices)
    {
        std::vector<std::pair<size_t,size_t>> triRanges, edgeRanges;
        triRanges.reserve(objIndices.size());
        edgeRanges.reserve(objIndices.size());
        for (int objIdx : objIndices) {
            triRanges.push_back(s.objTriangleRange[objIdx]);
            edgeRanges.push_back(s.objEdgeRange[objIdx]);
        }
        std::sort(triRanges.begin(), triRanges.end());
        std::sort(edgeRanges.begin(), edgeRanges.end());

        // Compaction keeps the allocations, so the capacities stay: the freed
        // tail is reused by later appends without regrowing.
        compactBufferMulti<vec3i, int>(s.mergedIndexBuffer, s.triangleToMeshIdBuffer, s.mergedIndexBuffer.size, triRanges);
        compactBufferMulti<vec2i, int>(s.edgeIndexBuffer, s.edgeToMeshIdBuffer, s.edgeIndexBuffer.size, edgeRanges);

        // shift each surviving range by the removed sizes to its left
        std::unordered_set<int> removedSet(objIndices.begin(), objIndices.end());
        for (size_t i = 0; i < s.objTriangleRange.size(); i++) {
            if (removedSet.count((int)i)) { s.objTriangleRange[i] = {0, 0}; continue; }
            long long shift = 0;
            for (const auto& r : triRanges) if (r.second <= s.objTriangleRange[i].first) shift += (long long)(r.second - r.first);
            s.objTriangleRange[i].first  -= shift;
            s.objTriangleRange[i].second -= shift;
        }
        for (size_t i = 0; i < s.objEdgeRange.size(); i++) {
            if (removedSet.count((int)i)) { s.objEdgeRange[i] = {0, 0}; continue; }
            long long shift = 0;
            for (const auto& r : edgeRanges) if (r.second <= s.objEdgeRange[i].first) shift += (long long)(r.second - r.first);
            s.objEdgeRange[i].first  -= shift;
            s.objEdgeRange[i].second -= shift;
        }
        // the same shift for every unit's edge range (culling, cull.h)
        for (size_t u = 0; u < s.unitEdgeRange.size() && u < s.units.size(); u++) {
            if (removedSet.count(s.units[u].objectId)) { s.unitEdgeRange[u] = {0, 0}; continue; }
            long long shift = 0;
            for (const auto& r : edgeRanges) if (r.second <= s.unitEdgeRange[u].first) shift += (long long)(r.second - r.first);
            s.unitEdgeRange[u].first  -= shift;
            s.unitEdgeRange[u].second -= shift;
        }
    }

    // Single-object version of removeObjectsFromMergedBuffer(): shifts only
    // the buffer tail. mergedVertexBuffer is never compacted (indices into it
    // stay valid).
    void SpatialJoinRenderer::removeObjectFromMergedBuffer(JoinSide& s, int objIdx)
    {
        const auto triRange = s.objTriangleRange[objIdx];
        shiftBufferTailLeft<vec3i, int>(s.mergedIndexBuffer, s.triangleToMeshIdBuffer,
                                         s.mergedIndexBuffer.size, triRange.first, triRange.second);

        // capacities stay (the allocations are kept; see removeObjectsFromMergedBuffer)
        const auto edgeRange = s.objEdgeRange[objIdx];
        shiftBufferTailLeft<vec2i, int>(s.edgeIndexBuffer, s.edgeToMeshIdBuffer,
                                         s.edgeIndexBuffer.size, edgeRange.first, edgeRange.second);

        // Shift ranges after the removed one; zero the removed object's own
        // (ids are never reused).
        const long long triShift = (long long)(triRange.second - triRange.first);
        const long long edgeShift = (long long)(edgeRange.second - edgeRange.first);
        for (size_t i = 0; i < s.objTriangleRange.size(); i++) {
            if ((int)i == objIdx) { s.objTriangleRange[i] = {0, 0}; continue; }
            if (s.objTriangleRange[i].first >= triRange.second) {
                s.objTriangleRange[i].first  -= triShift;
                s.objTriangleRange[i].second -= triShift;
            }
        }
        for (size_t i = 0; i < s.objEdgeRange.size(); i++) {
            if ((int)i == objIdx) { s.objEdgeRange[i] = {0, 0}; continue; }
            if (s.objEdgeRange[i].first >= edgeRange.second) {
                s.objEdgeRange[i].first  -= edgeShift;
                s.objEdgeRange[i].second -= edgeShift;
            }
        }
        // the same shift for every unit's edge range (culling, cull.h)
        for (size_t u = 0; u < s.unitEdgeRange.size() && u < s.units.size(); u++) {
            if (s.units[u].objectId == objIdx) { s.unitEdgeRange[u] = {0, 0}; continue; }
            if (s.unitEdgeRange[u].first >= edgeRange.second && edgeShift > 0) {
                s.unitEdgeRange[u].first  -= edgeShift;
                s.unitEdgeRange[u].second -= edgeShift;
            }
        }
    }

    // Upload a side's per-object vertex/index buffers (GAS build inputs),
    // using the piece-ordered index for partitioned objects.
    void SpatialJoinRenderer::uploadMeshData(JoinSide& s, const std::vector<TriangleMesh>& models,
                                             const std::vector<std::vector<vec3i>>* pieceOrderedIndex)
    {
        const int N = (int)models.size();
        s.vertexBuffers.resize(N);
        s.indexBuffers.resize(N);
        for (int i = 0; i < N; i++) {
            s.vertexBuffers[i].alloc_and_upload(models[i].vertex);
            const bool reordered = pieceOrderedIndex && !(*pieceOrderedIndex)[i].empty();
            s.indexBuffers[i].alloc_and_upload(reordered ? (*pieceOrderedIndex)[i] : models[i].index);
        }
    }

    // Concatenate all objects into one vertex/index buffer (indices rebased to
    // the global vertex numbering) plus a triangle -> object id map. Objects
    // are laid out contiguously in input order.
    void SpatialJoinRenderer::mergeMesh(const std::vector<TriangleMesh>& models, CUDABuffer& mergedVertexBuffer, CUDABuffer& mergedIndexBuffer, CUDABuffer& triangleToMeshIdBuffer)
    {
        mergedVertexBuffer.free();
        mergedIndexBuffer.free();

        std::vector<vec3f> mergedVertices;
        std::vector<vec3i> mergedIndices;
        std::vector<int> triangleToMeshId;

        size_t totalVertices = 0;
        size_t totalTriangles = 0;

        for (const auto& mesh : models)
        {
            totalVertices  += mesh.vertex.size();
            totalTriangles += mesh.index.size();
        }

        mergedVertices.reserve(totalVertices);
        mergedIndices.reserve(totalTriangles);
        triangleToMeshId.reserve(totalTriangles);

        size_t vertexOffset = 0;

        for (size_t meshID = 0; meshID < models.size(); meshID++)
        {
            const auto& mesh = models[meshID];

            mergedVertices.insert(
                mergedVertices.end(),
                mesh.vertex.begin(),
                mesh.vertex.end()
            );

            for (const auto& tri : mesh.index)
            {
                mergedIndices.push_back(vec3i(
                    tri.x + vertexOffset,
                    tri.y + vertexOffset,
                    tri.z + vertexOffset
                ));
                triangleToMeshId.push_back((int)meshID);
            }

            vertexOffset += mesh.vertex.size();
        }

        mergedVertexBuffer.alloc_and_upload(mergedVertices);
        mergedIndexBuffer.alloc_and_upload(mergedIndices);
        triangleToMeshIdBuffer.alloc_and_upload(triangleToMeshId);

        std::cout << "Merged mesh: "
                << mergedVertices.size() << " vertices, "
                << mergedIndices.size() << " triangles"
                << std::endl;
    }

    // Deduplicated edges of all objects (the rays traced at query time), in
    // the same global vertex numbering as mergeMesh(), concatenated in object
    // order so each object's (and each unit's) edges are one contiguous range.
    // Optionally records each unit's edge range for culling.
    void SpatialJoinRenderer::extractUniqueEdges(const std::vector<TriangleMesh>& models,
                                                  std::vector<vec2i>& outEdgeIndices,
                                                  std::vector<int>& outEdgeToMeshId,
                                                  const std::vector<std::vector<vec3i>>* pieceOrderedIndex,
                                                  const std::vector<Unit>* units,
                                                  std::vector<std::pair<size_t, size_t>>* unitEdgeRange,
                                                  std::vector<std::pair<size_t, size_t>>* objEdgeRange)
    {
        const int numModels = (int)models.size();

        // units are grouped by object in object order (partition.h):
        // object m's units are [unitStart[m], unitStart[m+1])
        std::vector<int> unitStart;
        if (units) {
            unitStart.assign(numModels + 1, 0);
            for (const Unit& u : *units) unitStart[u.objectId + 1]++;
            for (int m = 0; m < numModels; m++) unitStart[m + 1] += unitStart[m];
        }
        // per unit, [begin,end) within its own object's edge list
        std::vector<std::pair<size_t, size_t>> localRange(units ? units->size() : 0);

        // must match mergeMesh()'s vertex offsets exactly
        std::vector<size_t> vertexOffset(numModels + 1, 0);
        for (int m = 0; m < numModels; m++)
            vertexOffset[m + 1] = vertexOffset[m] + models[m].vertex.size();

        // Per-object output buffers (no cross-thread sync), concatenated in
        // object order so removal can compact one contiguous range per object.
        std::vector<std::vector<vec2i>> perObjectEdges(numModels);
        std::vector<std::vector<int>> perObjectMeshIds(numModels);

        // One object's unique edges, unit by unit in GAS order, recording
        // each unit's local edge range.
        auto processObject = [&](int m) {
            const auto& mesh = models[m];
            const std::vector<vec3i>& order = (units && pieceOrderedIndex && !(*pieceOrderedIndex)[m].empty()) ? (*pieceOrderedIndex)[m] : mesh.index;
            std::vector<size_t> segStart, segEdges;
            if (units)
                for (int u = unitStart[m]; u < unitStart[m + 1]; u++) segStart.push_back((*units)[u].triBegin);
            uniqueEdges(order.data(), order.size(), (int)vertexOffset[m], perObjectEdges[m],
                        units ? &segStart : nullptr, units ? &segEdges : nullptr);
            perObjectMeshIds[m].assign(perObjectEdges[m].size(), m);
            if (units) {
                size_t acc = 0;
                for (int u = unitStart[m], k = 0; u < unitStart[m + 1]; u++, k++) {
                    localRange[u].first = acc;
                    acc += segEdges[k];
                    localRange[u].second = acc;
                }
            }
        };
        // Small objects: one per thread. Large objects: one at a time with
        // parallel dedup inside, so the largest one does not bound the pass.
        std::vector<int> smallObjects, largeObjects;
        for (int m = 0; m < numModels; m++)
            (models[m].index.size() >= kParallelDedupMinTris ? largeObjects : smallObjects).push_back(m);
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < (int)smallObjects.size(); i++) processObject(smallObjects[i]);
        for (int m : largeObjects) processObject(m);

        size_t total = 0;
        for (const auto& v : perObjectEdges) total += v.size();
        outEdgeIndices.clear(); outEdgeIndices.reserve(total);
        outEdgeToMeshId.clear(); outEdgeToMeshId.reserve(total);
        if (unitEdgeRange) unitEdgeRange->assign(localRange.size(), {0, 0});
        if (objEdgeRange) objEdgeRange->resize(numModels);
        for (int m = 0; m < numModels; m++) {
            const size_t base = outEdgeIndices.size();
            if (objEdgeRange) (*objEdgeRange)[m] = {base, base + perObjectEdges[m].size()};
            if (unitEdgeRange)
                for (int u = unitStart[m]; u < unitStart[m + 1]; u++)
                    (*unitEdgeRange)[u] = {base + localRange[u].first, base + localRange[u].second};
            outEdgeIndices.insert(outEdgeIndices.end(), perObjectEdges[m].begin(), perObjectEdges[m].end());
            outEdgeToMeshId.insert(outEdgeToMeshId.end(), perObjectMeshIds[m].begin(), perObjectMeshIds[m].end());
        }
    }

} // namespace rtspatial3d
