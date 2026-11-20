#pragma once

// Exact shared-vertex contacts between objects of two sets. Meshes touching
// only at a bit-identical shared vertex intersect (CGAL do_intersect), but
// edge rays from that vertex graze the other mesh at t = 0, so the ray test
// misses them by floating-point tie-breaking. Here (a, b) is reported iff
// some vertex position occurs in both.
//
// Per side, positions are hashed by bit pattern into 4096 buckets, each
// sorted by position, so the join is a parallel per-bucket merge join.

#include "gdt/math/vec.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace rtspatial3d {

    using gdt::vec3f;

    // Vertex positions of one set of objects, bucketed for the merge join.
    class VertexIndex {
    public:
        static constexpr int kBucketBits = 12;
        static constexpr int kBuckets = 1 << kBucketBits;
        struct Entry { uint32_t x, y, z; int obj; }; // position bits + object id

        // objects[i] = pointer to object i's vertices and their count.
        void build(const std::vector<std::pair<const vec3f*, size_t>>& objects);
        // Adds one more object (incremental insert).
        void add(int obj, const vec3f* v, size_t n);

        // Per hash bucket: entries sorted by (position, object), unique;
        // empty until build()/add().
        std::vector<std::vector<Entry>> bucket;
        size_t size() const;
    };

    // Sorted distinct pairs (a in A, b in B) sharing a vertex position.
    // selfJoin: A == B; a == b is skipped and each pair appears in both
    // orders (the self-join result convention).
    std::vector<std::pair<int, int>> sharedVertexPairs(const VertexIndex& A, const VertexIndex& B, bool selfJoin);

    // Incremental insert: objects of `other` sharing a vertex with v.
    std::vector<int> sharedVertexObjects(const vec3f* v, size_t n, const VertexIndex& other);

    // RTSJ_TOUCH (default off; 1 enables the shared-vertex contact test).
    bool touchEnabledFromEnv();

} // namespace rtspatial3d
