// ======================================================================== //
// Copyright 2018-2019 Ingo Wald                                            //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

// Modified for 3D-RTSJ, starting from Ingo Wald's OptiX 7 course (Apache-2.0).

#include <optix_device.h>
#include "device/LaunchParams2.h"


namespace rtspatial3d {
  
  /*! launch parameters in constant memory, filled in by optix upon
      optixLaunch */
  extern "C" __constant__ LaunchParams optixLaunchParams;

  enum { SURFACE_RAY_TYPE=0, RAY_TYPE_COUNT };

  struct AllHitsPRD
  {
    int raySource;     // 0 = ray is an edge of set A (traced against B), 1 = edge of set B (traced against A)
    int sourceID;      // object id owning the ray's edge
  };
  
  static __forceinline__ __device__
  void *unpackPointer( uint32_t i0, uint32_t i1 )
  {
    const uint64_t uptr = static_cast<uint64_t>( i0 ) << 32 | i1;
    void*           ptr = reinterpret_cast<void*>( uptr ); 
    return ptr;
  }

  static __forceinline__ __device__
  void  packPointer( void* ptr, uint32_t& i0, uint32_t& i1 )
  {
    const uint64_t uptr = reinterpret_cast<uint64_t>( ptr );
    i0 = uptr >> 32;
    i1 = uptr & 0x00000000ffffffff;
  }

  template<typename T>
  static __forceinline__ __device__ T *getPRD()
  { 
    const uint32_t u0 = optixGetPayload_0();
    const uint32_t u1 = optixGetPayload_1();
    return reinterpret_cast<T*>( unpackPointer( u0, u1 ) );
  }
  
  // Unused (rays are traced with DISABLE_CLOSESTHIT); required to fill the SBT.
  extern "C" __global__ void __closesthit__radiance()
  {
  }

  // [Adapted from Pierce] Insert (mesh1Id, mesh2Id) into the open-addressing
  // hash set (linear probing, see insert_hash_table_edges in Pierce's
  // mesh_overlap_edges.cu). hashTableSize is a power of 2, so masking replaces
  // modulo. The one thread whose atomicCAS claims the EMPTY slot also appends
  // the pair to compactResults, so retrieval needs no table scan.
  static __forceinline__ __device__ void recordResultPair(int mesh1Id, int mesh2Id)
  {
    const unsigned long long key = (unsigned long long)packResultKey(mesh1Id, mesh2Id);
    const unsigned long long size = optixLaunchParams.hashTableSize;
    if (size == 0) return;

    unsigned long long h = resultHashMix(key) & (size - 1);
    for (int i = 0; i < 5000; ++i) {
      unsigned long long old = atomicCAS(&optixLaunchParams.hashTable[h], RESULT_HASH_EMPTY, key);
      if (old == RESULT_HASH_EMPTY) {
        unsigned int pos = atomicAdd(optixLaunchParams.compactCount, 1u);
        if (pos < optixLaunchParams.compactCapacity) {
          optixLaunchParams.compactResults[pos] = (ResultKey)key;
        }
        return;
      }
      if (old == key) return;  // pair already recorded
      h = (h + 1) & (size - 1);
    }
    // table full / pathological probe sequence: silently drop, same as Pierce.
  }

  // Any-hit: resolve the hit primitive's object id and record the pair.
  // optixGetInstanceId() = batch, optixGetSbtGASIndex() = slot (build input)
  // within that batch's GAS; object id = flatBatchObjectIds[batchOffset[batch] + slot].
  extern "C" __global__ void __anyhit__radiance()
  {
    AllHitsPRD* prd = getPRD<AllHitsPRD>();
    int instanceId = (int)optixGetInstanceId();

    if (prd->raySource == 1)
    {
      // ray from set B, hit in set A
      int sbtIdx = optixGetSbtGASIndex();
      int offset = optixLaunchParams.batchOffset1[instanceId];
      int mesh1Id = optixLaunchParams.flatBatchObjectIds1[offset + sbtIdx];
      int mesh2Id = prd->sourceID;
      recordResultPair(mesh1Id, mesh2Id);
    }
    else
    {
      // ray from set A, hit in set B
      int sbtIdx = optixGetSbtGASIndex();
      int offset = optixLaunchParams.batchOffset2[instanceId];
      int mesh2Id = optixLaunchParams.flatBatchObjectIds2[offset + sbtIdx];
      int mesh1Id = prd->sourceID;
      recordResultPair(mesh1Id, mesh2Id);
    }

    // Never accept a hit: the ray must keep going to report every
    // intersection along the edge, not just the nearest.
    optixIgnoreIntersection();
  }

  // Unused; required to fill the SBT.
  extern "C" __global__ void __miss__radiance()
  {
  }

  // Culling (cull.h): map ray index j among a side's kept edges to an edge
  // id. Kept unit k owns ray indices [prefix[k], prefix[k+1]) and its edges
  // start at begin[k]; binary search for k.
  static __forceinline__ __device__ int culledEdgeId(const int* prefix, const int* begin, int units, int j)
  {
    int lo = 0, hi = units - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (prefix[mid] <= j) lo = mid; else hi = mid - 1;
    }
    return begin[lo] + (j - prefix[lo]);
  }

  // Raygen: every unique edge of either side is one ray segment p1->p2,
  // traced against the other side's IAS. Ray indices [0, numUniqueEdges1)
  // are set-A edges, the rest set-B edges; threads cover them with a
  // grid-stride loop of stride dimension_x. With culling on, a ray index is
  // mapped to an edge id via culledEdgeId.
  extern "C" __global__ void __raygen__renderFrame()
  {

  
    const int ix = optixGetLaunchIndex().x;

    auto ver1 = (vec3f*) optixLaunchParams.vertexBuffer1;

    auto ver2 = (vec3f*) optixLaunchParams.vertexBuffer2;

    int idx_p1, idx_p2;
    vec3f p1, p2, rayDir;

    // 0 = both directions in one launch (default), 1 = set-A edges only,
    // 2 = set-B edges only (split-kernel experiment, see launchOnce()).
    const int rayGenMode = optixLaunchParams.rayGenMode;

    // idxOffset makes mode 2 reuse the set-B branch's index arithmetic.
    int N_tests;
    int idxOffset = 0;
    if (rayGenMode == 1) {
      N_tests = optixLaunchParams.numUniqueEdges1;
    } else if (rayGenMode == 2) {
      N_tests = optixLaunchParams.numUniqueEdges2;
      idxOffset = optixLaunchParams.numUniqueEdges1;
    } else {
      N_tests = optixLaunchParams.numUniqueEdges1 + optixLaunchParams.numUniqueEdges2;
    }
    int dimension_x = optixLaunchParams.dimension_x;


    AllHitsPRD resultPRD = {};

    for (int local_idx = ix; local_idx < N_tests; local_idx += dimension_x)
    {
      int thread_idx = local_idx + idxOffset;

      uint32_t u0, u1;
      packPointer( &resultPRD, u0, u1 );


      // set-A edge, traced against set B
      if (rayGenMode == 1 || (rayGenMode == 0 && thread_idx < optixLaunchParams.numUniqueEdges1)) {

        const int edgeId = optixLaunchParams.cullPrefix1
            ? culledEdgeId(optixLaunchParams.cullPrefix1, optixLaunchParams.cullBegin1, optixLaunchParams.cullUnits1, thread_idx)
            : thread_idx;
        resultPRD.sourceID = optixLaunchParams.edgeToMeshId1[edgeId];
        resultPRD.raySource = 0;

        vec2i edge = optixLaunchParams.edgeIndexBuffer1[edgeId];
        idx_p1 = edge.x;
        idx_p2 = edge.y;

        p1 = ver1[idx_p1];
        p2 = ver1[idx_p2];

        rayDir = normalize(p2 - p1);

        float dist = length(p2 - p1);

        // [Adapted from Pierce] tmin/tmax nudged one ULP off the endpoints
        // (trace_edge_multi_hits_edges in mesh_overlap_edges.cu): the
        // endpoints are mesh vertices, and an exact t=0 start makes the
        // hit/miss outcome depend on rounding. Avoids a scale-dependent epsilon.
        optixTrace(optixLaunchParams.traversable2,
               p1,
               rayDir,
               nextafterf(0.f, dist),       // tmin
               nextafterf(dist, INFINITY),  // tmax
               0.0f,   // rayTime
               OptixVisibilityMask( 255 ),
               OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
               SURFACE_RAY_TYPE,             // SBT offset
               RAY_TYPE_COUNT,               // SBT stride
               SURFACE_RAY_TYPE,             // missSBTIndex
               u0, u1 );

      }
      else {
        // set-B edge, traced against set A
        resultPRD.raySource = 1;

        const int localIdx = thread_idx - optixLaunchParams.numUniqueEdges1;
        const int edgeId = optixLaunchParams.cullPrefix2
            ? culledEdgeId(optixLaunchParams.cullPrefix2, optixLaunchParams.cullBegin2, optixLaunchParams.cullUnits2, localIdx)
            : localIdx;
        resultPRD.sourceID = optixLaunchParams.edgeToMeshId2[edgeId];

        vec2i edge = optixLaunchParams.edgeIndexBuffer2[edgeId];
        idx_p1 = edge.x;
        idx_p2 = edge.y;

        p1 = ver2[idx_p1];
        p2 = ver2[idx_p2];

        rayDir = normalize(p2 - p1);

        float dist = length(p2 - p1);

        optixTrace(optixLaunchParams.traversable1,
                p1,
                rayDir,
                nextafterf(0.f, dist),       // tmin
                nextafterf(dist, INFINITY),  // tmax
                0.0f,   // rayTime
                OptixVisibilityMask( 255 ),
                OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
                SURFACE_RAY_TYPE,             // SBT offset
                RAY_TYPE_COUNT,               // SBT stride
                SURFACE_RAY_TYPE,             // missSBTIndex
                u0, u1 );

      }

    }

  }
  
} // namespace rtspatial3d
