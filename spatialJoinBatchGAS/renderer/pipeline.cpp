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

// OptiX setup (context, module, programs, pipeline, SBT), the constructor
// (reads RTSJ_* overrides) and the ray-tracing launch.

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
// this include may only appear in a single source file:
#include <optix_function_table_definition.h>

namespace rtspatial3d {

    extern "C" char embedded_ptx_code[];

    /*! SBT record for a raygen program */
    struct __align__( OPTIX_SBT_RECORD_ALIGNMENT ) RaygenRecord
    {
        __align__( OPTIX_SBT_RECORD_ALIGNMENT ) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
        void *data;
    };

    /*! SBT record for a miss program */
    struct __align__( OPTIX_SBT_RECORD_ALIGNMENT ) MissRecord
    {
        __align__( OPTIX_SBT_RECORD_ALIGNMENT ) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
        void *data;
    };

    /*! SBT record for a hitgroup program */
    struct __align__( OPTIX_SBT_RECORD_ALIGNMENT ) HitgroupRecord
    {
        __align__( OPTIX_SBT_RECORD_ALIGNMENT ) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
        int objectID;
    };

    SpatialJoinRenderer::SpatialJoinRenderer()
    {
        // RTSJ_POOL_KEEP (default 1): keep freed cudaMallocAsync memory in the
        // device pool; with CUDA's default release threshold of 0 the next sync
        // after a query pays to unmap its buffers. 0 restores CUDA's default.
        if (!(std::getenv("RTSJ_POOL_KEEP") && std::atoi(std::getenv("RTSJ_POOL_KEEP")) == 0)) {
            cudaMemPool_t pool; int dev = 0; cudaGetDevice(&dev);
            cudaDeviceGetDefaultMemPool(&pool, dev);
            uint64_t keep = UINT64_MAX;
            cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep);
        }
        // Env overrides must be read before buildSBT(), which sizes the
        // hitgroup table from the sides' sbtCapacity.
        // RTSJ_BATCH_CAPACITY: fixed K for both sets (disables auto K*);
        // RTSJ_BATCH_CAPACITY_A / _B: fixed K for one set only, the other
        // keeps its auto K*.
        auto fixedCapacity = [](JoinSide& s, const char* e) {
            if (!e) return;
            s.sbtCapacity = std::atoi(e);
            s.capacityFromEnv = true;
        };
        fixedCapacity(sideA, std::getenv("RTSJ_BATCH_CAPACITY"));
        fixedCapacity(sideB, std::getenv("RTSJ_BATCH_CAPACITY"));
        fixedCapacity(sideA, std::getenv("RTSJ_BATCH_CAPACITY_A"));
        fixedCapacity(sideB, std::getenv("RTSJ_BATCH_CAPACITY_B"));
        // RTSJ_OWNED_CAPACITY_A / _B: fixed owned-batch capacity of one set
        // (calibration of e, scripts/calibrate.sh).
        if (const char* e = std::getenv("RTSJ_OWNED_CAPACITY_A")) sideA.ownedCapacityFromEnv = std::max(0, std::atoi(e));
        if (const char* e = std::getenv("RTSJ_OWNED_CAPACITY_B")) sideB.ownedCapacityFromEnv = std::max(0, std::atoi(e));
        // RTSJ_BATCH_TRIANGLE_CAP: per-batch triangle cap.
        if (const char* triEnv = std::getenv("RTSJ_BATCH_TRIANGLE_CAP")) BATCH_TRIANGLE_CAP = std::atoll(triEnv);
        // RTSJ_MEM_CAP=0: no memory-derived triangle cap on inserts.
        if (const char* e = std::getenv("RTSJ_MEM_CAP")) memoryCapEnabled = std::atoi(e) != 0;
        // RTSJ_EXPECTED_UPDATES / _B: index lifetime n_U of set A / set B
        // for the capacity choice (default unbounded).
        if (const char* e = std::getenv("RTSJ_EXPECTED_UPDATES")) sideA.expectedUpdates = std::max(0.0, std::atof(e));
        if (const char* e = std::getenv("RTSJ_EXPECTED_UPDATES_B")) sideB.expectedUpdates = std::max(0.0, std::atof(e));
        // RTSJ_EXPECTED_UNIQUE_PAIRS sizes the result hash table (power of 2).
        if (const char* rhEnv = std::getenv("RTSJ_EXPECTED_UNIQUE_PAIRS")) {
            unsigned long long expectedUnique = std::atoll(rhEnv);
            unsigned long long minSlots = (unsigned long long)(expectedUnique / RESULT_HASH_LOAD_FACTOR) + 1;
            unsigned long long size = 1ULL;
            while (size < minSlots) size <<= 1;
            RESULT_HASH_TABLE_SIZE = size;
        }
        std::cout << "#spatial join: batch capacity=" << sideA.sbtCapacity
                  << " objects, triangle cap=" << BATCH_TRIANGLE_CAP << std::endl;
        const MachineConstants& mc = machineConstants();
        std::cout << "#spatial join: machine constants c'=" << mc.c << " d'=" << mc.d
                  << " b1=" << mc.b1 << " e=" << mc.e << " delta=" << mc.delta << std::endl;

        std::cout << "#spatial join: init, create context, create module ..." << std::endl;
        initOptix();
        createContext();
        createModule();

        std::cout << "#spatial join: create raygen, miss, hit programs ..." << std::endl;
        createRaygenPrograms();
        createMissPrograms();
        createHitgroupPrograms();

        std::cout << "#spatial join: create pipline ..." << std::endl;
        createPipeline();

        std::cout << "#spatial join: build SBT table ..." << std::endl;
        buildSBT();
    }

    // Raise the side's SBT sizing high-water mark to its largest realized
    // batch and rebuild the SBT if it grew.
    void SpatialJoinRenderer::growSbtCapacityIfNeeded(JoinSide& s, int realizedMaxLeafSize)
    {
        if (realizedMaxLeafSize > s.sbtCapacity) {
            s.sbtCapacity = realizedMaxLeafSize;
            buildSBT();
        }
    }

    // Time one bare optixLaunch with the current launchParams (results are
    // allocated but never read back).
    double SpatialJoinRenderer::launchOnce(int rayGenMode)
    {
        launchParams.rayGenMode = rayGenMode;

        // query() frees the result map and launchParamsBuffer after each
        // query, so reallocate them here.
        allocResultPairs();

        launchParamsBuffer.resize(sizeof(launchParams));
        launchParamsBuffer.upload(&launchParams, 1);

        CUDA_SYNC_CHECK();
        auto tStart = std::chrono::high_resolution_clock::now();
        OPTIX_CHECK(optixLaunch(
            pipeline, stream,
            launchParamsBuffer.d_pointer(),
            launchParamsBuffer.sizeInBytes,
            &sbt,
            launchParams.dimension_x,
            1,
            1
            ));
        CUDA_SYNC_CHECK();
        auto tEnd = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> dt = tEnd - tStart;
        return dt.count();
    }

    /*! helper function that initializes optix and checks for errors */
    void SpatialJoinRenderer::initOptix()
    {
        std::cout << "#spatial join: initializing optix..." << std::endl;

        auto tCf = std::chrono::high_resolution_clock::now();
        cudaFree(0);
        auto tCfEnd = std::chrono::high_resolution_clock::now();
        std::cout << "#DEBUG cudaFree(0)=" << std::chrono::duration<double>(tCfEnd-tCf).count() << "s" << std::endl;
        int numDevices;
        auto tGc = std::chrono::high_resolution_clock::now();
        cudaGetDeviceCount(&numDevices);
        auto tGcEnd = std::chrono::high_resolution_clock::now();
        std::cout << "#DEBUG cudaGetDeviceCount=" << std::chrono::duration<double>(tGcEnd-tGc).count() << "s" << std::endl;
        if (numDevices == 0)
            throw std::runtime_error("#spatial join: no CUDA capable devices found!");
        std::cout << "#spatial join: found " << numDevices << " CUDA devices" << std::endl;

        auto tOi = std::chrono::high_resolution_clock::now();
        OPTIX_CHECK( optixInit() );
        auto tOiEnd = std::chrono::high_resolution_clock::now();
        std::cout << "#DEBUG optixInit()=" << std::chrono::duration<double>(tOiEnd-tOi).count() << "s" << std::endl;
        std::cout << GDT_TERMINAL_GREEN
              << "#spatial join: successfully initialized optix... yay!"
              << GDT_TERMINAL_DEFAULT << std::endl;
    }

    static void context_log_cb(unsigned int level,
                            const char *tag,
                            const char *message,
                            void *)
    {
        fprintf( stderr, "[%2d][%12s]: %s\n", (int)level, tag, message );
    }

    /*! creates the OptiX device context on GPU 0 */
    void SpatialJoinRenderer::createContext()
    {
        const int deviceID = 0;
        auto tSd = std::chrono::high_resolution_clock::now();
        CUDA_CHECK(SetDevice(deviceID));
        auto tSdEnd = std::chrono::high_resolution_clock::now();
        std::cout << "#DEBUG cudaSetDevice=" << std::chrono::duration<double>(tSdEnd-tSd).count() << "s" << std::endl;

        auto tSc = std::chrono::high_resolution_clock::now();
        CUDA_CHECK(StreamCreate(&stream));
        auto tScEnd = std::chrono::high_resolution_clock::now();
        std::cout << "#DEBUG cudaStreamCreate=" << std::chrono::duration<double>(tScEnd-tSc).count() << "s" << std::endl;

        auto tDp = std::chrono::high_resolution_clock::now();
        cudaGetDeviceProperties(&deviceProps, deviceID);
        auto tDpEnd = std::chrono::high_resolution_clock::now();
        std::cout << "#DEBUG cudaGetDeviceProperties=" << std::chrono::duration<double>(tDpEnd-tDp).count() << "s" << std::endl;
        std::cout << "#spatial join: running on device: " << deviceProps.name << std::endl;

        // [Adapted from Pierce] Pass 0 (the current CUDA context), as Pierce's
        // OptixContext does; avoids linking libcuda.so directly.
        auto tDcc = std::chrono::high_resolution_clock::now();
        OPTIX_CHECK(optixDeviceContextCreate(0, 0, &optixContext));
        auto tDccEnd = std::chrono::high_resolution_clock::now();
        std::cout << "#DEBUG optixDeviceContextCreate=" << std::chrono::duration<double>(tDccEnd-tDcc).count() << "s" << std::endl;

        auto tLc = std::chrono::high_resolution_clock::now();
        OPTIX_CHECK(optixDeviceContextSetLogCallback(optixContext,context_log_cb,nullptr,4));
        auto tLcEnd = std::chrono::high_resolution_clock::now();
        std::cout << "#DEBUG optixDeviceContextSetLogCallback=" << std::chrono::duration<double>(tLcEnd-tLc).count() << "s" << std::endl;
    }

    /*! creates the module from the embedded PTX (devicePrograms2.cu) */
    void SpatialJoinRenderer::createModule()
    {
        moduleCompileOptions.maxRegisterCount  = 50;
        moduleCompileOptions.optLevel          = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
        moduleCompileOptions.debugLevel        = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

        pipelineCompileOptions = {};
        pipelineCompileOptions.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING | OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipelineCompileOptions.usesMotionBlur     = false;
        pipelineCompileOptions.numPayloadValues   = 2;
        pipelineCompileOptions.numAttributeValues = 2;
        pipelineCompileOptions.exceptionFlags     = OPTIX_EXCEPTION_FLAG_NONE;
        pipelineCompileOptions.pipelineLaunchParamsVariableName = "optixLaunchParams";

        pipelineLinkOptions.maxTraceDepth          = 2;

        const std::string ptxCode = embedded_ptx_code;

        char log[2048];
        size_t sizeof_log = sizeof( log );
        #if OPTIX_VERSION >= 70700
            OPTIX_CHECK(optixModuleCreate(optixContext,
                                        &moduleCompileOptions,
                                        &pipelineCompileOptions,
                                        ptxCode.c_str(),
                                        ptxCode.size(),
                                        log,&sizeof_log,
                                        &module
                                        ));
        #else
            OPTIX_CHECK(optixModuleCreateFromPTX(optixContext,
                                        &moduleCompileOptions,
                                        &pipelineCompileOptions,
                                        ptxCode.c_str(),
                                        ptxCode.size(),
                                        log,
                                        &sizeof_log,
                                        &module
                                        ));
        #endif
        if (sizeof_log > 1) PRINT(log);
    }

    /*! does all setup for the raygen program(s) we are going to use */
    void SpatialJoinRenderer::createRaygenPrograms()
    {
        raygenPGs.resize(1);

        OptixProgramGroupOptions pgOptions = {};
        OptixProgramGroupDesc pgDesc    = {};
        pgDesc.kind                     = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        pgDesc.raygen.module            = module;
        pgDesc.raygen.entryFunctionName = "__raygen__renderFrame";

        char log[2048];
        size_t sizeof_log = sizeof( log );
        OPTIX_CHECK(optixProgramGroupCreate(optixContext,
                                        &pgDesc,
                                        1,
                                        &pgOptions,
                                        log,&sizeof_log,
                                        &raygenPGs[0]
                                        ));
        if (sizeof_log > 1) PRINT(log);
    }

    /*! does all setup for the miss program(s) we are going to use */
    void SpatialJoinRenderer::createMissPrograms()
    {
        missPGs.resize(1);

        OptixProgramGroupOptions pgOptions = {};
        OptixProgramGroupDesc pgDesc    = {};
        pgDesc.kind                     = OPTIX_PROGRAM_GROUP_KIND_MISS;
        pgDesc.miss.module            = module;
        pgDesc.miss.entryFunctionName = "__miss__radiance";

        char log[2048];
        size_t sizeof_log = sizeof( log );
        OPTIX_CHECK(optixProgramGroupCreate(optixContext,
                                        &pgDesc,
                                        1,
                                        &pgOptions,
                                        log,&sizeof_log,
                                        &missPGs[0]
                                        ));
        if (sizeof_log > 1) PRINT(log);
    }

    /*! does all setup for the hitgroup program(s) we are going to use */
    void SpatialJoinRenderer::createHitgroupPrograms()
    {
        hitgroupPGs.resize(1);

        OptixProgramGroupOptions pgOptions = {};
        OptixProgramGroupDesc pgDesc    = {};
        pgDesc.kind                     = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        pgDesc.hitgroup.moduleCH            = module;
        pgDesc.hitgroup.entryFunctionNameCH = "__closesthit__radiance";
        pgDesc.hitgroup.moduleAH            = module;
        pgDesc.hitgroup.entryFunctionNameAH = "__anyhit__radiance";

        char log[2048];
        size_t sizeof_log = sizeof( log );
        OPTIX_CHECK(optixProgramGroupCreate(optixContext,
                                        &pgDesc,
                                        1,
                                        &pgOptions,
                                        log,&sizeof_log,
                                        &hitgroupPGs[0]
                                        ));
        if (sizeof_log > 1) PRINT(log);
    }

    /*! assembles the full pipeline of all programs */
    void SpatialJoinRenderer::createPipeline()
    {
        std::vector<OptixProgramGroup> programGroups;
        for (auto pg : raygenPGs)
            programGroups.push_back(pg);
        for (auto pg : missPGs)
            programGroups.push_back(pg);
        for (auto pg : hitgroupPGs)
            programGroups.push_back(pg);

        char log[2048];
        size_t sizeof_log = sizeof( log );
        OPTIX_CHECK(optixPipelineCreate(optixContext,
                                    &pipelineCompileOptions,
                                    &pipelineLinkOptions,
                                    programGroups.data(),
                                    (int)programGroups.size(),
                                    log,&sizeof_log,
                                    &pipeline
                                    ));
        if (sizeof_log > 1) PRINT(log);

        OPTIX_CHECK(optixPipelineSetStackSize
                (
                 pipeline,
                 2*1024, // direct stack, callables from IS/AH
                 2*1024, // direct stack, callables from RG/MS/CH
                 2*1024, // continuation stack
                 2));    // max traversable graph depth (IAS -> GAS)
        if (sizeof_log > 1) PRINT(log);
    }

    /*! constructs the shader binding table */
    void SpatialJoinRenderer::buildSBT()
    {
        std::vector<RaygenRecord> raygenRecords;
        for (int i=0;i<raygenPGs.size();i++) {
            RaygenRecord rec;
            OPTIX_CHECK(optixSbtRecordPackHeader(raygenPGs[i],&rec));
            rec.data = nullptr;
            raygenRecords.push_back(rec);
        }
        raygenRecordsBuffer.alloc_and_upload(raygenRecords);
        sbt.raygenRecord = raygenRecordsBuffer.d_pointer();

        std::vector<MissRecord> missRecords;
        for (int i=0;i<missPGs.size();i++) {
            MissRecord rec;
            OPTIX_CHECK(optixSbtRecordPackHeader(missPGs[i],&rec));
            rec.data = nullptr;
            missRecords.push_back(rec);
        }
        missRecordsBuffer.alloc_and_upload(missRecords);
        sbt.missRecordBase          = missRecordsBuffer.d_pointer();
        sbt.missRecordStrideInBytes = sizeof(MissRecord);
        sbt.missRecordCount         = (int)missRecords.size();

        // Each unit in a batch has its own SBT record (sbtGASIndex), so the
        // table needs as many records as the larger side's largest batch. All
        // use the same hit group; object identity comes from the flat tables.
        int numObjects = std::max(sideA.sbtCapacity, sideB.sbtCapacity);
        std::vector<HitgroupRecord> hitgroupRecords;
        for (int i=0;i<numObjects;i++) {
            int objectType = 0;
            HitgroupRecord rec;
            OPTIX_CHECK(optixSbtRecordPackHeader(hitgroupPGs[objectType],&rec));
            rec.objectID = i;
            hitgroupRecords.push_back(rec);
        }
        hitgroupRecordsBuffer.alloc_and_upload(hitgroupRecords);
        sbt.hitgroupRecordBase          = hitgroupRecordsBuffer.d_pointer();
        sbt.hitgroupRecordStrideInBytes = sizeof(HitgroupRecord);
        sbt.hitgroupRecordCount         = (int)hitgroupRecords.size();
    }

    /*! launch once with the current launchParams */
    void SpatialJoinRenderer::render()
    {
        launchParamsBuffer.upload(&launchParams,1);

        OPTIX_CHECK(optixLaunch(
                            pipeline,stream,
                            launchParamsBuffer.d_pointer(),
                            launchParamsBuffer.sizeInBytes,
                            &sbt,
                            launchParams.dimension_x,
                            1,
                            1
                            ));
        CUDA_SYNC_CHECK();
    }

} // namespace rtspatial3d
