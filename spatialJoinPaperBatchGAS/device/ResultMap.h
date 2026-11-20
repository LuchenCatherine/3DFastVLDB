#pragma once

// Shared (host + device) result-pair encoding for the query's hash set.
// [Adapted from Pierce] Open-addressing hash set with linear probing that
// dedups (mesh1Id, mesh2Id) pairs at insert time (see Pierce's
// mesh_overlap_edges.cu / mesh_query_deduplication.cu).

#include <cstdint>

namespace rtspatial3d {

  using ResultKey = std::int64_t;  // packed (mesh1Id << 32) | mesh2Id

  __host__ __device__ inline ResultKey packResultKey(int mesh1Id, int mesh2Id) {
    return (static_cast<ResultKey>(mesh1Id) << 32) | static_cast<std::uint32_t>(mesh2Id);
  }
  __host__ __device__ inline int resultKeyMesh1(ResultKey k) { return (int)(k >> 32); }
  __host__ __device__ inline int resultKeyMesh2(ResultKey k) { return (int)(std::uint32_t)(k & 0xffffffffu); }

  // Sentinel marking an empty hash-table slot. Never a real key: that would
  // require mesh1Id == -1, which never occurs (ids are non-negative).
  constexpr unsigned long long RESULT_HASH_EMPTY = 0xFFFFFFFFFFFFFFFFULL;

  // [Adapted from Pierce] Same finalizer Pierce uses (see
  // insert_hash_table_edges in mesh_overlap_edges.cu): a MurmurHash3-style 64-bit mixer.
  __host__ __device__ inline unsigned long long resultHashMix(unsigned long long k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
  }

} // namespace rtspatial3d
