#pragma once

// Unique-edge extraction for one object, so each undirected edge is traced
// once. Triangles contribute (x,y), (y,z), (z,x) in order; an edge is emitted
// at its first occurrence, with that orientation, in first-occurrence order.
// Serial and parallel paths produce identical output.
//
// Parallel path (large objects): edge slots p = 3t + k are scattered by key
// into hash buckets, the smallest p per key is kept per bucket, and kept
// slots are compacted in p order.

#include "gdt/math/vec.h"

#include <cstddef>
#include <vector>

namespace rtspatial3d {

    using gdt::vec2i;
    using gdt::vec3i;

    // Objects with at least this many triangles use the parallel path
    // (only when called outside an OpenMP parallel region).
    constexpr size_t kParallelDedupMinTris = 1000000;

    // [Adapted from Pierce] Tracing each undirected edge once (hash-set
    // dedup, first occurrence kept) follows Pierce's edge extraction.
    // Emits unique edges of tris[0..T), adding vertexOffset to indices.
    // segStart (optional): ascending first triangles of segments (units),
    // segStart[0] == 0; segEdges receives emitted edges per segment, each
    // edge counted in the segment of its first occurrence.
    void uniqueEdges(const vec3i* tris, size_t T, int vertexOffset, std::vector<vec2i>& out,
                     const std::vector<size_t>* segStart = nullptr, std::vector<size_t>* segEdges = nullptr);

    // RTSJ_EDGE_DEDUP (default 1; 0 = emit all 3T edge slots). Results are
    // unchanged either way (pairs are deduplicated); only cost differs.
    bool edgeDedupEnabledFromEnv();

} // namespace rtspatial3d
