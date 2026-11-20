#pragma once

// Partitioning of large objects into units, the granularity that
// buildBatchedGAS() groups into batches. A small object is one unit; one with
// >= minTris triangles is split by binned SAH into compact pieces of at most
// pieceTris triangles, so tight piece boxes reject most rays early and enable
// culling. Only the GAS side is partitioned: rays and result pairs stay per
// object, since each unit records its parent objectId for the any-hit lookup.

#include "grouping/SpatialGrouper.h"
#include "gdt/math/vec.h"

#include <vector>

namespace rtspatial3d {

    using gdt::vec3i;
    struct TriangleMesh; // SpatialJoinRenderer2.h

    struct Unit {
        int objectId;       // owning object (index into the models vector)
        size_t triBegin;    // first triangle of this unit in pieceOrderedIndex[objectId]
                            // (the original index if unsplit), which is uploaded
                            // unchanged as the object's GAS index buffer
        size_t triCount;    // number of triangles in this unit
        AABB box;           // bounds of this unit's triangles
    };

    struct PartitionResult {
        // All units, in object order.
        std::vector<Unit> units;
        // Per object: models[i].index reordered so each unit is a contiguous
        // [triBegin, triBegin + triCount) range; uploaded as the object's
        // index buffer. Empty if not partitioned (original index is used).
        std::vector<std::vector<vec3i>> pieceOrderedIndex;
        int numPartitioned = 0;
        double seconds = 0.0;
    };

    // RTSJ_PARTITION_MIN_TRIS (default 30000): partition objects with at
    // least this many triangles; smaller ones gain little. <= 0 disables.
    long long partitionMinTrisFromEnv();
    // RTSJ_PIECE_TRIS (default 1024): max triangles per piece. Finer pieces
    // cull more but cost build time; 1024 is the compromise.
    int pieceTrisFromEnv();
    // RTSJ_BATCH_PER_OBJECT (default 1; 0 = mixed batching): batch a
    // partitioned object's pieces only among themselves (owned leaves).
    bool batchPerObjectFromEnv();

    // Partitions every object (one object per OpenMP thread).
    PartitionResult partitionLargeObjects(const std::vector<TriangleMesh>& models,
                                          long long minTris, int pieceTris);

    // Splits per-triangle boxes into pieces of <= pieceTris triangles (as
    // triangle-id lists); same pieces as SpatialGrouper(pieceTris).bulkLoad(),
    // computed in parallel.
    std::vector<std::vector<int>> sahPartitionParallel(const std::vector<AABB>& triBoxes, int pieceTris);

    // Partitions one object (also used by incremental insert). If it was
    // split, pieceOrderedIndex receives its reordered triangles, else empty.
    std::vector<Unit> partitionObject(const TriangleMesh& m, int objectId,
                                         long long minTris, int pieceTris,
                                         std::vector<vec3i>& pieceOrderedIndex);

} // namespace rtspatial3d
