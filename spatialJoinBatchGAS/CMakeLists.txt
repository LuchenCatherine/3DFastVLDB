# ======================================================================== #
# Copyright 2018-2019 Ingo Wald                                            #
#                                                                          #
# Licensed under the Apache License, Version 2.0 (the "License");          #
# you may not use this file except in compliance with the License.         #
# You may obtain a copy of the License at                                  #
#                                                                          #
#     http://www.apache.org/licenses/LICENSE-2.0                           #
#                                                                          #
# Unless required by applicable law or agreed to in writing, software      #
# distributed under the License is distributed on an "AS IS" BASIS,        #
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. #
# See the License for the specific language governing permissions and      #
# limitations under the License.                                           #
# ======================================================================== #

# Modified for 3D-RTSJ, starting from Ingo Wald's OptiX 7 course (Apache-2.0).

find_package(Boost REQUIRED COMPONENTS filesystem)
find_package(OpenMP REQUIRED)

include_directories(${OptiX_INCLUDE})
# headers are included relative to this folder, e.g. "cull/cull.h"
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# Device programs, embedded as PTX for OptiX.
cuda_compile_and_embed(embedded_ptx_code device/devicePrograms2.cu)

# Culling kernel: a regular CUDA library, not PTX, compiled for one GPU
# architecture: RTSJ_CUDA_ARCH (e.g. 89 = RTX 4090, 120 = RTX 5090), by
# default the compute capability of the first GPU (nvidia-smi), else 89.
if (NOT RTSJ_CUDA_ARCH)
  execute_process(COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
                  OUTPUT_VARIABLE _cc OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  string(REGEX MATCH "^[0-9]+\\.[0-9]+" _cc "${_cc}")
  string(REPLACE "." "" _cc "${_cc}")
  if (NOT _cc)
    set(_cc 89)
  endif()
  set(RTSJ_CUDA_ARCH ${_cc} CACHE STRING "CUDA architecture of the culling kernel (89 = RTX 4090, 120 = RTX 5090)")
endif()
message(STATUS "rtsjCullGpu: sm_${RTSJ_CUDA_ARCH}")
cuda_add_library(rtsjCullGpu STATIC cull/cull_gpu.h cull/cull_gpu.cu OPTIONS -O3 -std=c++14 -gencode arch=compute_${RTSJ_CUDA_ARCH},code=sm_${RTSJ_CUDA_ARCH})

add_executable(mainPaperBatchGAS
  ${embedded_ptx_code}
  main2.cpp
  experiments/experiments.h
  experiments/common.cpp
  experiments/join.cpp
  experiments/incremental.cpp
  experiments/update.cpp
  experiments/update_random.cpp
  experiments/insert_stream.cpp
  experiments/removal.cpp
  experiments/batch_insert.cpp
  experiments/batch_removal.cpp
  experiments/raygen_mode.cpp
  renderer/SpatialJoinRenderer2.h
  renderer/JoinSide.h
  renderer/pipeline.cpp
  renderer/TriangleMesh.cpp
  renderer/build.cpp
  renderer/raybuffers.cpp
  renderer/update.cpp
  renderer/query.cpp
  device/LaunchParams2.h
  device/ResultMap.h
  grouping/SpatialGrouper.h
  partition/partition.h
  partition/partition.cpp
  cull/cull.h
  cull/cull.cpp
  edge_dedup/edge_dedup.h
  edge_dedup/edge_dedup.cpp
  touch/touch.h
  touch/touch.cpp
  util/CUDABuffer.h
  util/optix7.h
  )

target_link_libraries(mainPaperBatchGAS
  gdt
  ${optix_LIBRARY}
  ${CUDA_LIBRARIES}
  ${Boost_LIBRARIES}
  OpenMP::OpenMP_CXX
  rtsjCullGpu
  )
