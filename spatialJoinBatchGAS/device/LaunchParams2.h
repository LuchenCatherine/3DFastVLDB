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

#pragma once

#include "gdt/math/vec.h"
#include "util/optix7.h"
#include "util/CUDABuffer.h"
#include "device/ResultMap.h"

namespace rtspatial3d {
  using namespace gdt;
  
  // Device-side launch parameters. Suffix 1 = set A, suffix 2 = set B
  // (result pairs are (set-A id, set-B id)). Each side's meshes are
  // concatenated into one vertex/index buffer.
  struct LaunchParams
  {
    OptixTraversableHandle traversable1;
    OptixTraversableHandle traversable2;

    vec3f* vertexBuffer1;
    vec3i* indexBuffer1;
    int* triangleToMeshId1; // owning object id per triangle

    int numVertices1;
    int numTriangles1;
    int numMeshes1;

    // Unique edges of set A (SpatialJoinRenderer::extractUniqueEdges()):
    // edgeIndexBuffer1[e] = (vertex a, vertex b), edgeToMeshId1[e] = owning
    // object id. One ray per unique edge.
    vec2i* edgeIndexBuffer1;
    int* edgeToMeshId1;
    int numUniqueEdges1;

    // Batch lookup for hits against traversable1: optixGetInstanceId() is
    // the batch, optixGetSbtGASIndex() the slot within it, and the object id
    // is flatBatchObjectIds1[batchOffset1[batch] + slot].
    int* batchOffset1;
    int* flatBatchObjectIds1;

    // Same lookup for traversable2. In a self-join these alias the set-A
    // tables.
    int* batchOffset2;
    int* flatBatchObjectIds2;

    vec3f* vertexBuffer2;
    vec3i* indexBuffer2;
    int* triangleToMeshId2; // owning object id per triangle

    int numVertices2;
    int numTriangles2;
    int numMeshes2;

    vec2i* edgeIndexBuffer2;
    int* edgeToMeshId2;
    int numUniqueEdges2;

    // Query-time unit culling (cull.h). When cullPrefix1 is non-null, side
    // 1 traces only the edges of its kept units: numUniqueEdges1 is their
    // total, kept unit k owns ray indices [cullPrefix1[k], cullPrefix1[k+1])
    // and its edges start at edge id cullBegin1[k]. Same for side 2.
    int* cullPrefix1 = nullptr;
    int* cullBegin1 = nullptr;
    int cullUnits1 = 0;
    int* cullPrefix2 = nullptr;
    int* cullBegin2 = nullptr;
    int cullUnits2 = 0;

    // [Adapted from Pierce] Result pairs: open-addressing hash set with
    // linear probing (see ResultMap.h, recordResultPair in
    // devicePrograms2.cu); dedups (A,B) pairs at insert time.
    unsigned long long* hashTable;
    unsigned long long hashTableSize; // power of 2

    // Each unique pair is also appended here by the thread that inserted it,
    // so retrieval costs O(unique pairs), not O(hashTableSize).
    ResultKey* compactResults;
    unsigned int* compactCount;
    unsigned int compactCapacity;

    // Launch dimension (raygen grid-stride step)
    int dimension_x = 8;

    // 0 = both directions in one launch (default), 1 = set-A edges only,
    // 2 = set-B edges only.
    int rayGenMode = 0;
  };

} // namespace rtspatial3d
