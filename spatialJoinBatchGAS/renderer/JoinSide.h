#pragma once

// State of one side of the join (set A or set B). Both sides are indexed and
// maintained the same way: per-object GAS inputs, the merged ray buffers
// (vertices, triangles, unique edges), units grouped into batches with one
// GAS per batch under an IAS, the culling index and the touch index.
// SpatialJoinRenderer holds one JoinSide per set.

#include "util/CUDABuffer.h"
#include "grouping/SpatialGrouper.h"
#include "partition/partition.h"
#include "cull/cull.h"
#include "cull/cull_gpu.h"
#include "touch/touch.h"

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rtspatial3d {

    struct JoinSide {
        explicit JoinSide(bool b) : isB(b) {}
        JoinSide(const JoinSide&) = delete;
        JoinSide& operator=(const JoinSide&) = delete;

        const bool isB;
        const char* label() const { return isB ? "B" : "A"; }
        bool built = false;   // buildSide() has run
        int numLive = 0;      // live objects (ids are never reused)
        // ids ever assigned, live or removed (a removed id keeps its freed slot)
        int numObjectIds() const { return (int)vertexBuffers.size(); }
        // optional names by object id, used only to label dumped pairs; the
        // index never reads them, so they can be set before the build. Must
        // also cover ids still to be inserted (numObjectIds(), +1, ...), or
        // a pair dump is skipped silently (joinResident, query.cpp).
        std::vector<std::string> names;

        // ---- per-object GAS build inputs, by object id ----
        std::vector<CUDABuffer> vertexBuffers;
        std::vector<CUDABuffer> indexBuffers;

        // ---- merged ray buffers, object-contiguous; capacities (elements)
        // stay >= .size so inserts grow them by amortized 1.25x ----
        CUDABuffer mergedVertexBuffer;       // all objects' vertices; edges index into it
        size_t mergedVertexCapacity = 0;
        // unique edges (extractUniqueEdges()): one ray per entry
        CUDABuffer edgeIndexBuffer;
        CUDABuffer edgeToMeshIdBuffer;
        size_t edgeCapacity = 0;
        // per-object [begin,end) in the edge buffers, used to excise removed
        // objects
        std::vector<std::pair<size_t, size_t>> objEdgeRange;

        // ---- index: units grouped into batches, one GAS per batch ----
        // Indexed by unit id: units[u] gives its object and triangle range;
        // objectUnits[obj] lists an object's units (empty once removed).
        std::vector<Unit> units;
        std::vector<AABB> unitBoxes;
        std::vector<long long> unitTriangles;
        std::vector<std::vector<int>> objectUnits;
        std::vector<int> objectGroup;        // batching group per object (TriangleMesh::group)
        SpatialGrouper grouper;              // leaves = batches
        std::vector<CUDABuffer> gasBuffers;  // by batch (= grouper leaf = IAS instance id)
        std::vector<OptixTraversableHandle> traversables;
        OptixTraversableHandle ias = 0;
        CUDABuffer iasBuffer;
        // any-hit lookup tables (LaunchParams::batchOffset1/2): batch k's
        // slots start at batchOffset[k]; each slot holds its parent object id
        CUDABuffer batchOffsetBuffer;
        CUDABuffer flatBatchObjectIdsBuffer;

        // ---- batch capacity ----
        // SBT sizing: high-water mark of this side's largest batch, or the
        // fixed K from RTSJ_BATCH_CAPACITY[_A/_B] (capacityFromEnv)
        int sbtCapacity = 1;
        bool capacityFromEnv = false;
        // index lifetime n_U (RTSJ_EXPECTED_UPDATES[_B]; 0 = unbounded)
        double expectedUpdates = 0.0;
        // fixed owned-batch capacity (from the environment), kept for
        // inserts; otherwise Eq. kstar-own per object. autoCapacity = no
        // fixed K was given
        int ownedCapacity = 1;
        bool autoCapacity = false;
        // fixed owned capacity (RTSJ_OWNED_CAPACITY_A / _B; calibration of
        // e only), 0 = Eq. kstar or the fixed K
        int ownedCapacityFromEnv = 0;
        // bytes per triangle of one batch rebuild (temp + output + compacted
        // copy), measured in the bulk build; bounds the batches an insert
        // may rebuild (applyMemoryTriangleCap)
        double rebuildBytesPerTriangle = 0.0;

        // ---- query-time unit culling (cull.h) ----
        // each unit's [begin,end) in edgeIndexBuffer
        std::vector<std::pair<size_t, size_t>> unitEdgeRange;
        BoxBVH cullBvh;
        bool cullValid = false;    // false: units cannot be mapped to edges, trace every edge
        bool cullDirty = false;    // cullBvh needs a full rebuild before the next culled query
        // incremental path: updates patch cullBvh in place and record the
        // change; the next culled query uploads only that (syncCull)
        BoxBVH::Update cullUpdate;
        int cullFirstNewUnit = -1; // first unit appended since the last GPU sync
        bool cullPending = false;
        // culling only pays off with a partitioned (multi-unit) object;
        // otherwise it repeats the IAS's own box test
        bool partitioned = false;
        GpuCullSide gpuCull;

        // ---- exact shared-vertex contacts (touch.h, RTSJ_TOUCH) ----
        VertexIndex touchIndex;
        bool touchIndexValid = false;

        // Partition of an object passed to updateRayBuffersForInsert(),
        // consumed by the following insert (edges appended unit by unit so
        // culling stays valid), by object id.
        struct PendingInsert {
            int objId = -1;
            std::vector<Unit> units;
            std::vector<vec3i> pieceOrderedIndex;
            std::vector<std::pair<size_t, size_t>> unitEdgeRange;
            double partitionSeconds = 0;
        };
        std::unordered_map<int, PendingInsert> pendingInserts;
    };

} // namespace rtspatial3d
