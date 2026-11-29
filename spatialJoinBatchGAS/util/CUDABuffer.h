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

#include "util/optix7.h"
// common std stuff
#include <vector>
#include <assert.h>


namespace rtspatial3d {

  /*! simple wrapper for creating, and managing a device-side CUDA
      buffer */
  struct CUDABuffer {
    inline __device__ __host__ CUdeviceptr d_pointer() const
    { return (CUdeviceptr)d_ptr; }

    //! re-size buffer to given number of bytes
    void resize(size_t size)
    {
      if (d_ptr) free();
      alloc(size);
    }
    
    //! allocate to given number of bytes
    void alloc(size_t size)
    {
      assert(d_ptr == nullptr);
      this->sizeInBytes = size;
      // stream-ordered on the default stream (pool retention: RTSJ_POOL_KEEP)
      CUDA_CHECK(MallocAsync( (void**)&d_ptr, sizeInBytes, 0));
    }

    //! free allocated memory
    void free()
    {
      CUDA_CHECK(FreeAsync(d_ptr, 0));

      d_ptr = nullptr;
      sizeInBytes = 0;

    }

    template<typename T>
    void alloc_and_upload(const std::vector<T> &vt)
    {
      this->size = vt.size();
      alloc(vt.size()*sizeof(T));
      upload((const T*)vt.data(),vt.size());
    }
    
    template<typename T>
    void upload(const T *t, size_t count)
    {
      assert(d_ptr != nullptr);
      assert(sizeInBytes == count*sizeof(T));
      CUDA_CHECK(MemcpyAsync(d_ptr, (void *)t,
                         count*sizeof(T), cudaMemcpyHostToDevice));  
    }
    
    template<typename T>
    void download(T *t, size_t count)
    {
      assert(d_ptr != nullptr);
      assert(sizeInBytes == count*sizeof(T));
      CUDA_CHECK(Memcpy((void *)t, d_ptr,
                        count*sizeof(T), cudaMemcpyDeviceToHost));
    }
    
    size_t sizeInBytes { 0 };

    // element count (set by alloc_and_upload / callers)
    size_t size { 0 };
    void  *d_ptr { nullptr };
  };

} // namespace rtspatial3d
