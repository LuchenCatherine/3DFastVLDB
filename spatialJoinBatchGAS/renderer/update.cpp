// Incremental updates of either set: insert/remove objects, keep the side's
// grouper, batch GASes, culling index and touch index in sync.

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

    // Insert one object up to (not including) the shared-structure refresh:
    // partition, upload, register units, place them into batches (marking
    // touched batches in `dirty`), and update the touch and cull indexes.
    // insertObject() stages one object; insertObjects() stages many.
    SpatialJoinRenderer::StagedInsert SpatialJoinRenderer::stageObject(JoinSide& s, const TriangleMesh& newModel, std::vector<char>& dirty)
    {
        // ---- partition exactly as buildSide() does (partition.h) ----
        const int newObjIndex = s.numObjectIds();
        auto tPartStart = std::chrono::high_resolution_clock::now();
        std::vector<vec3i> pieceOrderedIndex;
        std::vector<Unit> newUnits;
        std::vector<std::pair<size_t, size_t>> newUnitEdgeRange;
        double partitionSeconds = 0;
        auto pending = s.pendingInserts.find(newObjIndex);
        if (pending != s.pendingInserts.end()) {
            // already partitioned, edges appended unit by unit (updateRayBuffersForInsert)
            newUnits = std::move(pending->second.units);
            pieceOrderedIndex = std::move(pending->second.pieceOrderedIndex);
            newUnitEdgeRange = std::move(pending->second.unitEdgeRange);
            partitionSeconds = pending->second.partitionSeconds;
            s.pendingInserts.erase(pending);
        } else {
            newUnits = partitionObject(newModel, newObjIndex, partitionMinTrisFromEnv(), pieceTrisFromEnv(), pieceOrderedIndex);
            partitionSeconds = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tPartStart).count();
            s.cullValid = false; // edges not appended unit by unit: culling can no longer map units to edges
        }

        s.objectGroup.push_back(newModel.group);
        s.vertexBuffers.emplace_back();
        s.indexBuffers.emplace_back();
        s.vertexBuffers.back().alloc_and_upload(newModel.vertex);
        s.indexBuffers.back().alloc_and_upload(pieceOrderedIndex.empty() ? newModel.index : pieceOrderedIndex);

        s.objectUnits.emplace_back();
        for (size_t k = 0; k < newUnits.size(); k++) {
            const Unit& u = newUnits[k];
            const int unitId = (int)s.units.size();
            s.units.push_back(u);
            s.unitEdgeRange.push_back(k < newUnitEdgeRange.size() ? newUnitEdgeRange[k] : std::pair<size_t, size_t>(0, 0));
            s.unitBoxes.push_back(u.box);
            s.unitTriangles.push_back((long long)u.triCount);
            s.objectUnits.back().push_back(unitId);
        }

        // ---- place units into batches ----
        // A partitioned object's units are grouped among themselves into new
        // owned batches (the side's owned capacity), so only its own
        // triangles are built; a single unit goes into an existing batch
        // (chooseLeaf + split, SpatialGrouper.h).
        const std::vector<int>& ids = s.objectUnits.back();
        // owned capacity: fixed from the environment, else Eq. kstar-own for
        // this object (as in buildBatchedGAS), else the fixed K
        int ownedCap = s.grouper.leafCapacity;
        if (s.ownedCapacityFromEnv > 0) ownedCap = std::max(1, std::min(s.ownedCapacity, (int)ids.size()));
        else if (s.autoCapacity) {
            long long t = 0;
            for (int unitId : ids) t += s.unitTriangles[unitId];
            ownedCap = ownedKStar((int)ids.size(), (double)t / ids.size(), s.expectedUpdates);
        }
        // Any partitioned object gets owned batches, as in buildBatchedGAS;
        // with ownedCap == 1 each piece is its own batch (insertUnit would
        // instead mix the pieces into shared batches).
        const bool newBatches = ids.size() > 1;
        if (newBatches) {
            std::vector<AABB> boxes;
            std::vector<long long> tris;
            for (int unitId : ids) { boxes.push_back(s.unitBoxes[unitId]); tris.push_back(s.unitTriangles[unitId]); }
            SpatialGrouper local(ownedCap, s.grouper.leafTriangleCapacity);
            local.bulkLoad(boxes, tris);
            int maxLeaf = 0;
            for (const auto& leaf : local.leaves) maxLeaf = std::max(maxLeaf, (int)leaf.unitIndices.size());
            growSbtCapacityIfNeeded(s, maxLeaf); // owned batches may exceed the bulk build's largest leaf
            for (auto& leaf : local.leaves) {
                for (int& k : leaf.unitIndices) k = ids[k]; // local index -> global unit id
                if (batchPerObjectFromEnv()) leaf.owner = newObjIndex; // see buildBatchedGAS
                s.grouper.leaves.push_back(std::move(leaf));
                s.gasBuffers.emplace_back();
                s.traversables.emplace_back();
                dirty.push_back(1);
            }
        } else {
            for (int unitId : ids) insertUnit(s, unitId, dirty);
        }
        touchAddObject(s, newObjIndex, newModel);
        if (newUnits.size() > 1) s.partitioned = true;
        if (newUnitEdgeRange.empty()) s.cullDirty = true;
        else cullInsertUnits(s, ids);
        StagedInsert st;
        st.partitionSeconds = partitionSeconds;
        st.numUnits = newUnits.size();
        st.newBatches = newBatches;
        return st;
    }

    // Largest batch (in triangles) whose rebuild fits in the device memory
    // now free, counting memory the pool keeps but no buffer uses, with 20%
    // headroom for the IAS rebuild, lookup tables and driver. Applied to the
    // side's grouper, whose ChooseLeaf avoids and whose split breaks up any
    // batch over it, and to the local grouper of a partitioned object's
    // batches.
    long long SpatialJoinRenderer::applyMemoryTriangleCap(JoinSide& s)
    {
        long long cap = BATCH_TRIANGLE_CAP;
        if (memoryCapEnabled && s.rebuildBytesPerTriangle > 0) {
            size_t freeBytes = 0, totalBytes = 0;
            CUDA_CHECK(MemGetInfo(&freeBytes, &totalBytes));
            cudaMemPool_t pool; int dev = 0;
            CUDA_CHECK(GetDevice(&dev));
            CUDA_CHECK(DeviceGetDefaultMemPool(&pool, dev));
            uint64_t reserved = 0, used = 0;
            CUDA_CHECK(MemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
            CUDA_CHECK(MemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
            const double avail = (double)freeBytes + (double)(reserved > used ? reserved - used : 0);
            cap = std::min(cap, std::max(1LL, (long long)(0.8 * avail / s.rebuildBytesPerTriangle)));
        }
        s.grouper.leafTriangleCapacity = cap;
        return cap;
    }

    // Insert one object in two steps: the ray buffers, then the index.
    // Returns the seconds of the ray-buffer step.
    double SpatialJoinRenderer::insertObject(Set set, const TriangleMesh& newModel)
    {
        auto tRayStart = std::chrono::high_resolution_clock::now();
        updateRayBuffersForInsert(set, {&newModel});
        const double rayBufferSeconds = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tRayStart).count();

        updateIndexForInsert(set, newModel);
        return rayBufferSeconds;
    }

    // Second step of insertObject(): stage the object (its partition comes
    // from updateRayBuffersForInsert), rebuild the touched batches' GASes,
    // regenerate the flat lookup tables, and rebuild the IAS. Its
    // "INCREMENTAL ADD" line times this step only.
    void SpatialJoinRenderer::updateIndexForInsert(Set set, const TriangleMesh& newModel)
    {
        JoinSide& s = side(set);
        CUDA_SYNC_CHECK();
        auto tStart = std::chrono::high_resolution_clock::now();
        const long long memCap = applyMemoryTriangleCap(s);

        auto tInsertStart = std::chrono::high_resolution_clock::now();
        std::vector<char> dirty(s.grouper.leaves.size(), 0);
        const StagedInsert staged = stageObject(s, newModel, dirty);
        auto tInsertEnd = std::chrono::high_resolution_clock::now();

        auto tRebuildStart = std::chrono::high_resolution_clock::now();
        const std::array<long long, 3> rebuilt = rebuildDirtyLeaves(s, dirty);
        auto tRebuildEnd = std::chrono::high_resolution_clock::now();

        // ---- regenerate the flat batch-lookup tables (O(numBatches + N)) ----
        auto tFlatStart = std::chrono::high_resolution_clock::now();
        uploadFlatTables(s);
        auto tFlatEnd = std::chrono::high_resolution_clock::now();
        const int numBatches = (int)s.grouper.leaves.size();

        // rebuild only the IAS; untouched batches' GASes are reused
        auto tIasStart = std::chrono::high_resolution_clock::now();
        s.ias = buildIAS(s.traversables, s.iasBuffer);
        auto tIasEnd = std::chrono::high_resolution_clock::now();

        s.numLive += 1;

        CUDA_SYNC_CHECK();
        auto tEnd = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt = tEnd - tStart;

        size_t gasTotalBytes = 0;
        for (const auto& gb : s.gasBuffers) gasTotalBytes += gb.sizeInBytes;
        size_t iasBytes = s.iasBuffer.sizeInBytes;

        std::cout << "#spatial join: INCREMENTAL ADD" << (s.isB ? " (set B)" : "") << (staged.newBatches ? " (new batches)" : "")
                   << ": partition=" << staged.partitionSeconds
                   << "s (" << staged.numUnits << " unit(s), " << newModel.index.size() << " triangles) insert="
                   << std::chrono::duration<double>(tInsertEnd - tInsertStart).count()
                   << "s leafRebuild=" << std::chrono::duration<double>(tRebuildEnd - tRebuildStart).count()
                   << "s (" << rebuilt[0] << " leaf/leaves, " << rebuilt[1] << " units, " << rebuilt[2] << " triangles) "
                   << "flatTableRegen=" << std::chrono::duration<double>(tFlatEnd - tFlatStart).count()
                   << "s iasRebuild=" << std::chrono::duration<double>(tIasEnd - tIasStart).count()
                   << "s TOTAL=" << dt.count() << "s (new N=" << s.numLive << ", numBatches=" << numBatches << "), "
                   << "new total accel mem = " << ((gasTotalBytes + iasBytes) / 1024.0 / 1024.0) << " MB "
                   << "(GAS=" << (gasTotalBytes / 1024.0 / 1024.0) << " MB, IAS=" << (iasBytes / 1024.0 / 1024.0) << " MB)"
                   << std::endl;
        std::cout << "#spatial join: insert memory cap: " << memCap << " triangles per batch ("
                  << s.rebuildBytesPerTriangle << " B/triangle rebuild)" << std::endl;
    }

    // Batched insert: append and stage every object as single inserts would,
    // then rebuild each touched batch, the lookup tables and the IAS once.
    // Mesh ids are assigned consecutively from numObjectIds().
    void SpatialJoinRenderer::insertObjects(Set set, const std::vector<TriangleMesh>& models)
    {
        if (models.empty()) return;
        JoinSide& s = side(set);
        CUDA_SYNC_CHECK();
        auto tStart = std::chrono::high_resolution_clock::now();
        applyMemoryTriangleCap(s);
        std::vector<char> dirty(s.grouper.leaves.size(), 0);
        long long units = 0;
        std::vector<const TriangleMesh*> ptrs;
        for (const TriangleMesh& m : models) ptrs.push_back(&m);
        updateRayBuffersForInsert(set, ptrs);
        auto tAppendEnd = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < models.size(); i++)
            units += (long long)stageObject(s, models[i], dirty).numUnits;
        auto tStageEnd = std::chrono::high_resolution_clock::now();
        const std::array<long long, 3> rebuilt = rebuildDirtyLeaves(s, dirty);
        auto tRebuildEnd = std::chrono::high_resolution_clock::now();
        uploadFlatTables(s);
        auto tFlatEnd = std::chrono::high_resolution_clock::now();
        s.ias = buildIAS(s.traversables, s.iasBuffer);
        auto tIasEnd = std::chrono::high_resolution_clock::now();
        s.numLive += (int)models.size();
        CUDA_SYNC_CHECK();
        auto tEnd = std::chrono::high_resolution_clock::now();
        auto sec = [](std::chrono::high_resolution_clock::time_point a, std::chrono::high_resolution_clock::time_point b) {
            return std::chrono::duration<double>(b - a).count(); };
        std::cout << "#spatial join: BATCH ADD" << (s.isB ? " (set B)" : "") << " (" << models.size() << " objects, " << units << " units): append="
                   << sec(tStart, tAppendEnd) << "s stage=" << sec(tAppendEnd, tStageEnd) << "s leafRebuild=" << sec(tStageEnd, tRebuildEnd)
                   << "s (" << rebuilt[0] << " leaf/leaves, " << rebuilt[1] << " units, " << rebuilt[2] << " triangles) "
                   << "flatTableRegen=" << sec(tRebuildEnd, tFlatEnd) << "s iasRebuild=" << sec(tFlatEnd, tIasEnd)
                   << "s TOTAL=" << sec(tStart, tEnd) << "s (new N=" << s.numLive << ", numBatches=" << s.grouper.leaves.size() << ")"
                   << std::endl;
    }

    // Insert one unit into an existing batch (ChooseLeaf + split) and mark
    // the batches it grew or created dirty.
    void SpatialJoinRenderer::insertUnit(JoinSide& s, int unitId, std::vector<char>& dirty)
    {
        const int obj = s.units[unitId].objectId;
        const int group = obj < (int)s.objectGroup.size() ? s.objectGroup[obj] : -1;
        std::vector<int> changed = s.grouper.insert(unitId, s.unitBoxes[unitId], s.unitTriangles[unitId], s.unitBoxes, s.unitTriangles, group);
        const size_t numLeaves = s.grouper.leaves.size();
        s.gasBuffers.resize(numLeaves);
        s.traversables.resize(numLeaves);
        dirty.resize(numLeaves, 0);
        for (int leafIdx : changed) dirty[leafIdx] = 1;
    }

    // Remove one unit from its batch, marking changed batches dirty and
    // mirroring the grouper's swap-with-last leaf erase in the GAS arrays.
    SpatialGrouper::RemoveResult SpatialJoinRenderer::removeUnit(JoinSide& s, int unitId, std::vector<char>& dirty, int leafHint)
    {
        SpatialGrouper::RemoveResult rr = s.grouper.remove(unitId, s.unitBoxes, s.unitTriangles, leafHint);
        // rr.changed indexes the leaves before the swap-with-last erase, so
        // mark first, then mirror the erase (the mark moves with the leaf).
        for (int leafIdx : rr.changed) dirty[leafIdx] = 1;
        for (int idx : rr.removed) s.gasBuffers[idx].free();
        if (rr.movedTo >= 0 && rr.movedFrom != rr.movedTo) {
            s.gasBuffers[rr.movedTo] = std::move(s.gasBuffers[rr.movedFrom]);
            s.traversables[rr.movedTo] = s.traversables[rr.movedFrom];
            dirty[rr.movedTo] = dirty[rr.movedFrom];
        }
        const size_t numLeaves = s.grouper.leaves.size();
        s.gasBuffers.resize(numLeaves);
        s.traversables.resize(numLeaves);
        dirty.resize(numLeaves);
        return rr;
    }

    // Remove a set of units. Owned batches whose units are all being removed
    // are dropped whole (much cheaper than unit-by-unit removal); the rest
    // are removed one at a time.
    void SpatialJoinRenderer::removeUnits(JoinSide& s, const std::vector<int>& unitIds, std::vector<char>& dirty)
    {
        // Descending order: dropOwnedLeaf() swaps the last leaf into the freed
        // slot, and that leaf was already examined.
        std::unordered_set<int> pending(unitIds.begin(), unitIds.end());
        for (int l = (int)s.grouper.leaves.size() - 1; l >= 0; l--) {
            const SpatialGrouper::Leaf& leaf = s.grouper.leaves[l];
            if (leaf.owner < 0) continue;
            if (!std::all_of(leaf.unitIndices.begin(), leaf.unitIndices.end(),
                             [&](int u) { return pending.count(u) > 0; })) continue;
            for (int u : leaf.unitIndices) pending.erase(u);
            const SpatialGrouper::RemoveResult rr = s.grouper.dropOwnedLeaf(l);
            for (int idx : rr.removed) s.gasBuffers[idx].free();
            if (rr.movedTo >= 0 && rr.movedFrom != rr.movedTo) {
                s.gasBuffers[rr.movedTo] = std::move(s.gasBuffers[rr.movedFrom]);
                s.traversables[rr.movedTo] = s.traversables[rr.movedFrom];
                dirty[rr.movedTo] = dirty[rr.movedFrom];
            }
            const size_t numLeaves = s.grouper.leaves.size();
            s.gasBuffers.resize(numLeaves);
            s.traversables.resize(numLeaves);
            dirty.resize(numLeaves);
        }
        std::vector<int> rest;
        for (int u : unitIds) if (pending.count(u)) rest.push_back(u);
        if (rest.empty()) return;

        // leafOf[u]: the leaf holding pending unit u, kept current for the
        // leaves each remove() touches; a stale entry only costs a full scan.
        std::unordered_map<int, int> leafOf;
        leafOf.reserve(rest.size());
        for (int u : rest) leafOf.emplace(u, -1);
        auto refresh = [&](int leafIdx) {
            if (leafIdx < 0 || leafIdx >= (int)s.grouper.leaves.size()) return;
            for (int u : s.grouper.leaves[leafIdx].unitIndices) {
                auto it = leafOf.find(u);
                if (it != leafOf.end()) it->second = leafIdx;
            }
        };
        for (int l = 0; l < (int)s.grouper.leaves.size(); l++) refresh(l);

        for (int u : rest) {
            const SpatialGrouper::RemoveResult rr = removeUnit(s, u, dirty, leafOf[u]);
            leafOf.erase(u);
            // only the shrunk/merge-target leaves and the moved slot change
            for (int l : rr.changed) refresh(l);
            refresh(rr.movedTo);
        }
    }

    // Remove object `id`: remove its units from their batches, rebuild
    // touched batches, compact the merged buffers, then refresh the flat
    // tables and the IAS. Object ids are never reused.
    void SpatialJoinRenderer::removeObject(Set set, int id)
    {
        JoinSide& s = side(set);
        CUDA_SYNC_CHECK();
        auto tStart = std::chrono::high_resolution_clock::now();
        cullRemoveObject(s, id);

        // remove all units first, then rebuild each touched batch once
        auto tRemoveStart = std::chrono::high_resolution_clock::now();
        std::vector<char> dirty(s.grouper.leaves.size(), 0);
        const size_t leavesBefore = s.grouper.leaves.size();
        removeUnits(s, s.objectUnits[id], dirty);
        auto tRemoveEnd = std::chrono::high_resolution_clock::now();

        auto tRebuildStart = std::chrono::high_resolution_clock::now();
        const std::array<long long, 3> rebuilt = rebuildDirtyLeaves(s, dirty);
        auto tRebuildEnd = std::chrono::high_resolution_clock::now();

        auto tBufStart = std::chrono::high_resolution_clock::now();
        removeObjectFromMergedBuffer(s, id);
        // the shift runs on the GPU asynchronously: wait for it, so its time
        // is reported here and not in the next synchronizing step (IAS)
        CUDA_SYNC_CHECK();
        auto tBufEnd = std::chrono::high_resolution_clock::now();

        // Tombstone the object's per-object buffers: ids are never renumbered,
        // so the slot stays as a hole but its GPU memory is freed.
        s.vertexBuffers[id].free();
        s.indexBuffers[id].free();
        const size_t removedUnits = s.objectUnits[id].size();
        s.objectUnits[id].clear();
        touchRemoveObjects(s, {id});

        auto tFlatStart = std::chrono::high_resolution_clock::now();
        uploadFlatTables(s);
        auto tFlatEnd = std::chrono::high_resolution_clock::now();
        const int numBatches = (int)s.grouper.leaves.size();

        // OptiX cannot build a zero-instance IAS: leave it empty.
        auto tIasStart = std::chrono::high_resolution_clock::now();
        if (numBatches > 0) {
            s.ias = buildIAS(s.traversables, s.iasBuffer);
        } else {
            s.iasBuffer.free();
            s.ias = 0;
        }
        auto tIasEnd = std::chrono::high_resolution_clock::now();

        s.numLive = numBatches > 0 ? s.numLive - 1 : 0;

        CUDA_SYNC_CHECK();
        auto tEnd = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt = tEnd - tStart;

        size_t gasTotalBytes = 0;
        for (const auto& gb : s.gasBuffers) gasTotalBytes += gb.sizeInBytes;
        size_t iasBytes = s.iasBuffer.sizeInBytes;

        std::cout << "#spatial join: INCREMENTAL REMOVE" << (s.isB ? " (set B)" : "") << ": remove=" << std::chrono::duration<double>(tRemoveEnd - tRemoveStart).count()
                   << "s leafRebuild=" << std::chrono::duration<double>(tRebuildEnd - tRebuildStart).count()
                   << "s (" << removedUnits << " unit(s) removed, " << rebuilt[0] << " leaf/leaves rebuilt, "
                   << (long long)leavesBefore - (long long)numBatches << " net leaves freed, "
                   << rebuilt[1] << " units, " << rebuilt[2] << " triangles) "
                   << "mergedBufferExcise=" << std::chrono::duration<double>(tBufEnd - tBufStart).count()
                   << "s flatTableRegen=" << std::chrono::duration<double>(tFlatEnd - tFlatStart).count()
                   << "s iasRebuild=" << std::chrono::duration<double>(tIasEnd - tIasStart).count()
                   << "s TOTAL=" << dt.count() << "s (new N=" << s.numLive << ", numBatches=" << numBatches << "), "
                   << "new total accel mem = " << ((gasTotalBytes + iasBytes) / 1024.0 / 1024.0) << " MB "
                   << "(GAS=" << (gasTotalBytes / 1024.0 / 1024.0) << " MB, IAS=" << (iasBytes / 1024.0 / 1024.0) << " MB)"
                   << std::endl;
    }

    // Batched remove: like removeObject() for each id, but every touched
    // batch, the merged buffers, the flat tables and the IAS are updated once.
    void SpatialJoinRenderer::removeObjects(Set set, const std::vector<int>& ids)
    {
        if (ids.empty()) return;
        if (ids.size() == 1) { removeObject(set, ids[0]); return; }
        JoinSide& s = side(set);
        CUDA_SYNC_CHECK();
        auto tStart = std::chrono::high_resolution_clock::now();
        for (int id : ids) cullRemoveObject(s, id);

        // remove all units of all objects, then rebuild each touched batch once
        auto tRemoveStart = std::chrono::high_resolution_clock::now();
        std::vector<char> dirty(s.grouper.leaves.size(), 0);
        const long long leavesBefore = (long long)s.grouper.leaves.size();
        std::vector<int> unitIds;
        for (int id : ids) unitIds.insert(unitIds.end(), s.objectUnits[id].begin(), s.objectUnits[id].end());
        removeUnits(s, unitIds, dirty);
        const std::array<long long, 3> rebuilt = rebuildDirtyLeaves(s, dirty);
        const long long totalFreed = leavesBefore - (long long)s.grouper.leaves.size();
        auto tRemoveEnd = std::chrono::high_resolution_clock::now();

        // one compaction pass over the merged buffers for all objects
        auto tBufStart = std::chrono::high_resolution_clock::now();
        removeObjectsFromMergedBuffer(s, ids);
        // the shift runs on the GPU asynchronously: wait for it, so its time
        // is reported here and not in the next synchronizing step (IAS)
        CUDA_SYNC_CHECK();
        auto tBufEnd = std::chrono::high_resolution_clock::now();

        for (int id : ids) {
            s.vertexBuffers[id].free(); s.indexBuffers[id].free(); s.objectUnits[id].clear();
        }
        touchRemoveObjects(s, ids);

        auto tFlatStart = std::chrono::high_resolution_clock::now();
        uploadFlatTables(s);
        auto tFlatEnd = std::chrono::high_resolution_clock::now();
        const int numBatches = (int)s.grouper.leaves.size();

        auto tIasStart = std::chrono::high_resolution_clock::now();
        if (numBatches > 0) {
            s.ias = buildIAS(s.traversables, s.iasBuffer);
        } else {
            s.iasBuffer.free();
            s.ias = 0;
        }
        auto tIasEnd = std::chrono::high_resolution_clock::now();

        s.numLive = std::max(0, s.numLive - (int)ids.size());

        CUDA_SYNC_CHECK();
        auto tEnd = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt = tEnd - tStart;

        size_t gasTotalBytes = 0;
        for (const auto& gb : s.gasBuffers) gasTotalBytes += gb.sizeInBytes;
        size_t iasBytes = s.iasBuffer.sizeInBytes;

        std::cout << "#spatial join: BATCH REMOVE" << (s.isB ? " (set B)" : "") << " (" << ids.size() << " objects): remove=" << std::chrono::duration<double>(tRemoveEnd - tRemoveStart).count()
                   << "s (" << rebuilt[0] << " leaf/leaves changed, " << totalFreed << " leaf/leaves freed total, "
                   << rebuilt[1] << " objects, " << rebuilt[2] << " triangles rebuilt total) "
                   << "mergedBufferExcise=" << std::chrono::duration<double>(tBufEnd - tBufStart).count()
                   << "s flatTableRegen=" << std::chrono::duration<double>(tFlatEnd - tFlatStart).count()
                   << "s iasRebuild=" << std::chrono::duration<double>(tIasEnd - tIasStart).count()
                   << "s TOTAL=" << dt.count() << "s (new N=" << s.numLive << ", numBatches=" << numBatches << "), "
                   << "new total accel mem = " << ((gasTotalBytes + iasBytes) / 1024.0 / 1024.0) << " MB "
                   << "(GAS=" << (gasTotalBytes / 1024.0 / 1024.0) << " MB, IAS=" << (iasBytes / 1024.0 / 1024.0) << " MB)"
                   << std::endl;
    }

    // Keeps the cached shared-vertex pairs (touch.h) in step with an insert:
    // probe the new object against the side it is joined with, then index
    // it (a self join probes set A before adding, so it cannot match itself).
    // Pairs stay (set-A id, set-B id).
    void SpatialJoinRenderer::touchAddObject(JoinSide& s, int id, const TriangleMesh& m)
    {
        if (!touchEnabledFromEnv()) return;
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t added = 0;
        // after a self join the cached pairs do not involve set B
        if (touchPairsValid && !(s.isB && touchPairsSelf)) {
            const JoinSide& other = (touchPairsSelf || s.isB) ? sideA : sideB;
            for (int b : sharedVertexObjects(m.vertex.data(), m.vertex.size(), other.touchIndex)) {
                if (other.objectUnits[b].empty()) continue; // removed object
                if (touchPairsSelf) {
                    touchPairs.push_back({id, b});
                    touchPairs.push_back({b, id});
                    added += 2;
                } else {
                    touchPairs.push_back(s.isB ? std::make_pair(b, id) : std::make_pair(id, b));
                    added++;
                }
            }
        }
        s.touchIndex.add(id, m.vertex.data(), m.vertex.size());
        std::cout << "#spatial join: [addObject set " << s.label() << "] touch: +" << added << " shared-vertex pairs, took "
                   << std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count() << " seconds" << std::endl;
    }

    // Removed objects' index entries stay (ids are never reused) and are
    // filtered whenever pairs are recomputed; cached pairs are dropped here.
    void SpatialJoinRenderer::touchRemoveObjects(JoinSide& s, const std::vector<int>& ids)
    {
        if (!touchEnabledFromEnv() || !touchPairsValid || (s.isB && touchPairsSelf)) return;
        std::unordered_set<int> gone(ids.begin(), ids.end());
        touchPairs.erase(std::remove_if(touchPairs.begin(), touchPairs.end(), [&](const std::pair<int, int>& p) {
            return s.isB ? gone.count(p.second) > 0
                         : gone.count(p.first) || (touchPairsSelf && gone.count(p.second));
        }), touchPairs.end());
    }

} // namespace rtspatial3d
