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

// Modified for 3DFast, starting from Ingo Wald's OptiX 7 course (Apache-2.0).

#pragma once
#include <map>
#include <unordered_map>

#include "util/CUDABuffer.h"
#include "device/LaunchParams2.h"
#include "renderer/JoinSide.h"
#include "grouping/SpatialGrouper.h"
#include "partition/partition.h"
#include "cull/cull.h"
#include "cull/cull_gpu.h"
#include "touch/touch.h"
#include <fstream>
#include "gdt/math/AffineSpace.h"
#include <chrono>
#include <cmath>
#include <iostream>
#include <fstream>
#include <memory>
#include <vector>
#include <utility>
#include <array>

namespace rtspatial3d {

    struct TriangleMesh {

        void addCube(const vec3f &center, const vec3f &size);
        void addUnitCube(const affine3f &xfm);

        // load a triangle mesh from an OFF file
        void addTriangleMesh(const std::string& off_file_path);

        std::vector<vec3f> vertex;
        std::vector<vec3i> index;
        // batching group (RTSJ_GROUP_BY_PREFIX=1: file-name prefix before
        // "__", e.g. a HuBMAP organ); -1 = ungrouped
        int group = -1;
    };

    // The two sides of a join; result pairs are (set-A id, set-B id).
    enum class Set { A, B };

    /*! GPU 3D spatial join of two object sets with OptiX. Both sets are
        indexed the same way (JoinSide.h) and both can be updated in place.
        Each object is partitioned into units (a whole small object, or one
        piece of a large one); units are grouped into batches, one GAS per
        batch, with one IAS over the batches. Rays are the unique edges of
        each side, traced against the other side's IAS; the any-hit program
        records each (A,B) object pair in a GPU hash set. */
    class SpatialJoinRenderer
    {
        public:
            /*! initializes OptiX: context, module, programs, pipeline, SBT */
            SpatialJoinRenderer();

            /*! launches the ray-tracing kernel with the current launch params */
            void render();

            /*! builds set A's index from scratch; object id = index in models */
            void render(const std::vector<TriangleMesh>& models, const int launchDim);

            /*! joins set B (query_models) against set A. isSelfJoin joins set A
                with itself; reuseQueryCache keeps the resident set-B index
                (query_models is then ignored); otherwise set B is rebuilt from
                query_models. dumpPairsCsvPath, if set, receives the pairs by
                name.
                Note on naming: "query" (query_models, query-side GAS, the
                reuseQueryCache flag) names set B, the second dataset, for
                historical reasons. The join itself is symmetric: both sides
                are built by the same pipeline, one launch traces the edges of
                each side against the other's triangles, and either side can be
                updated incrementally. One query() call = one full join of the
                two indexes (the paper's "Query" in Table 3). */
            void query(const std::vector<TriangleMesh> &query_models, bool isSelfJoin = false, bool reuseQueryCache = false, const std::string& dumpPairsCsvPath = "");
            /*! joins the resident set-A and set-B indexes */
            void queryResident(const std::string& dumpPairsCsvPath = "") { joinResident(false, dumpPairsCsvPath, BuildTimes()); }

            // ---- incremental updates, either set ----
            /*! inserts one object with the next free id, numObjectIds():
                updateRayBuffersForInsert (partition, unique edges, ray
                buffers), then updateIndexForInsert (batches, only the touched
                batch GASes, lookup tables, IAS). Returns the seconds of the
                ray-buffer step, for experiments that report it apart from the
                index step */
            double insertObject(Set s, const TriangleMesh& model);
            /*! inserts several objects (ids numObjectIds(), +1, ...) with one
                append, one rebuild of each touched batch, one table upload and
                one IAS rebuild */
            void insertObjects(Set s, const std::vector<TriangleMesh>& models);
            /*! removes object `id`: its units leave their batches (only
                touched batch GASes are rebuilt), its triangles and edges are
                excised from the ray buffers, and the IAS is rebuilt. Ids are
                never reused or renumbered. */
            void removeObject(Set s, int id);
            /*! batch remove: compacts the ray buffers in one pass and
                rebuilds each touched batch GAS and the IAS once */
            void removeObjects(Set s, const std::vector<int>& ids);

            /*! re-runs the last query()'s launch with the given rayGenMode
                (0 both directions, 1 set-A edges only, 2 set-B edges only);
                returns the launch's wall-clock seconds */
            double launchOnce(int rayGenMode);

            // object names by id, used only to label pairs in dumped CSVs
            std::vector<std::string>& names(Set s) { return side(s).names; }

        protected:
            JoinSide sideA{false}, sideB{true};
            JoinSide& side(Set s) { return s == Set::A ? sideA : sideB; }

            // ---- OptiX setup ----
            void initOptix();

            /*! creates the OptiX device context on the primary GPU */
            void createContext();

            /*! creates the module from the embedded devicePrograms2 PTX */
            void createModule();

            void createRaygenPrograms();

            void createMissPrograms();

            void createHitgroupPrograms();

            void createPipeline();

            /*! builds the SBT; the hitgroup table is sized by the larger
                side's largest batch (JoinSide::sbtCapacity) */
            void buildSBT();

            // ---- bulk build ----
            // Wall-clock seconds of the steps of buildSide().
            struct BuildTimes {
                double partition = 0, upload = 0, merge = 0, edgeDedup = 0, touch = 0,
                       accelBuild = 0, ias = 0, cullIndex = 0, total = 0;
            };
            /*! builds one side's index from scratch: partition, upload,
                merged ray buffers, unique edges, touch index, batched GASes,
                IAS and culling index. Frees the side's previous index. */
            BuildTimes buildSide(JoinSide& s, const std::vector<TriangleMesh>& models);
            /*! frees every device buffer of a side and clears its state */
            void releaseSide(JoinSide& s);

            /*! uploads one vertex/index buffer per object; pieceOrderedIndex,
                if given, replaces an object's index buffer with its
                partition-reordered triangles (empty entry = original). */
            void uploadMeshData(JoinSide& s, const std::vector<TriangleMesh>& models,
                                const std::vector<std::vector<vec3i>>* pieceOrderedIndex);

            /*! concatenates all meshes' vertices into one buffer, the global
                vertex numbering the edges (the rays) index into */
            void mergeVertices(const std::vector<TriangleMesh>& models, CUDABuffer& mergedVertexBuffer);

            /*! extracts each object's unique edges (global vertex-index pairs,
                offset as in mergeVertices()) and their owning object id. Parallel
                over whole objects with no locking, since no edge spans two
                objects. With units given, partitioned objects are visited in
                pieceOrderedIndex order so every unit's edges are contiguous;
                unitEdgeRange[u] receives unit u's [begin,end).
                objEdgeRange[m], if given, receives object m's [begin,end). */
            void extractUniqueEdges(const std::vector<TriangleMesh>& models,
                                     std::vector<vec2i>& outEdgeIndices,
                                     std::vector<int>& outEdgeToMeshId,
                                     const std::vector<std::vector<vec3i>>* pieceOrderedIndex = nullptr,
                                     const std::vector<Unit>* units = nullptr,
                                     std::vector<std::pair<size_t, size_t>>* unitEdgeRange = nullptr,
                                     std::vector<std::pair<size_t, size_t>>* objEdgeRange = nullptr);

            /*! groups the side's units into batches (SpatialGrouper) and
                builds one GAS per batch, one build input per unit, in
                memory-bounded waves; fills the side's grouper, GAS arrays and
                any-hit lookup tables, and chooses its capacities. */
            void buildBatchedGAS(JoinSide& s, const std::vector<TriangleMesh>& models);

            /*! builds an IAS with one instance per traversable (instance id = index) */
            OptixTraversableHandle buildIAS(const std::vector<OptixTraversableHandle>& traversables, CUDABuffer& iasBuffer);

            // ---- join ----
            /*! the join launch over the resident sides (set B = set A for a
                self join); bt = set B's build times for the breakdown line */
            void joinResident(bool isSelfJoin, const std::string& dumpPairsCsvPath, const BuildTimes& bt);

        protected:
            // ---- OptiX state ----
            CUstream           stream;
            cudaDeviceProp     deviceProps;

            OptixDeviceContext optixContext;

            OptixPipeline               pipeline;
            OptixPipelineCompileOptions pipelineCompileOptions = {};
            OptixPipelineLinkOptions    pipelineLinkOptions = {};

            OptixModule                 module;
            OptixModuleCompileOptions   moduleCompileOptions = {};

            std::vector<OptixProgramGroup> raygenPGs;
            CUDABuffer raygenRecordsBuffer;
            std::vector<OptixProgramGroup> missPGs;
            CUDABuffer missRecordsBuffer;
            std::vector<OptixProgramGroup> hitgroupPGs;
            CUDABuffer hitgroupRecordsBuffer;
            OptixShaderBindingTable sbt = {};

            LaunchParams launchParams;
            CUDABuffer   launchParamsBuffer;

            // ---- incremental update helpers ----
            /*! insert step 1 (ray side): partitions the objects and appends
                their vertices, triangles and unique edges to the set's merged
                ray buffers (amortized 1.25x growth). They get ids
                numObjectIds(), +1, ...; each partition is kept in
                pendingInserts for that object's stageObject() */
            void updateRayBuffersForInsert(Set s, const std::vector<const TriangleMesh*>& models);
            /*! insert step 2 (index side) for one object: stageObject, then
                rebuild the touched batch GASes, the lookup tables and the IAS */
            void updateIndexForInsert(Set s, const TriangleMesh& model);
            /*! one object's insert up to the shared-structure refresh:
                register its units and place them into batches, marking
                touched batches in `dirty` (no GAS rebuild) */
            struct StagedInsert { double partitionSeconds = 0; size_t numUnits = 0; bool newBatches = false; };
            StagedInsert stageObject(JoinSide& s, const TriangleMesh& model, std::vector<char>& dirty);
            /*! rebuilds batch leafIdx's GAS from its current units */
            void rebuildLeafGAS(JoinSide& s, int leafIdx);
            // One grouper insert()/remove() of a unit, mirrored onto the
            // side's GAS arrays; `dirty` stays index-aligned with the leaves
            // (incl. remove()'s swap-with-last). Call rebuildDirtyLeaves()
            // once afterwards so each leaf is rebuilt once.
            void insertUnit(JoinSide& s, int unitId, std::vector<char>& dirty);
            SpatialGrouper::RemoveResult removeUnit(JoinSide& s, int unitId, std::vector<char>& dirty, int leafHint = -1);
            // removes several units with leaf hints from one scan of the leaves
            void removeUnits(JoinSide& s, const std::vector<int>& unitIds, std::vector<char>& dirty);
            // Rebuilds every dirty leaf's GAS; returns {leaves, units, triangles} rebuilt.
            std::array<long long, 3> rebuildDirtyLeaves(JoinSide& s, const std::vector<char>& dirty);
            // Regenerates the side's any-hit lookup tables from its leaves.
            void uploadFlatTables(JoinSide& s);
            // Lookup tables + IAS over the side's current batches (an empty
            // side has no IAS, which OptiX cannot build with zero instances).
            void refreshIndex(JoinSide& s);
            // Bounds the side's batches an insert may rebuild by the device
            // memory left free; returns the triangle cap.
            long long applyMemoryTriangleCap(JoinSide& s);
            /*! excises objects' triangles/edges from the side's merged ray
                buffers (mergedVertexBuffer is left untouched: removed
                vertices just become unreferenced) and shifts the recorded
                ranges; one object shifts only the buffer tail */
            void removeObjectFromMergedBuffer(JoinSide& s, int objIdx);
            void removeObjectsFromMergedBuffer(JoinSide& s, const std::vector<int>& objIndices);
            // Persistent scratch for buffer compaction on remove, grown by
            // doubling and sized in bytes (backs both triangle and edge
            // buffers). Reused to avoid alloc/free churn in the async pool.
            CUDABuffer scratchIdx, scratchMid;
            size_t scratchIdxCapacityBytes = 0, scratchMidCapacityBytes = 0;
            void ensureScratchCapacity(size_t bytesIdx, size_t bytesMid);
            // removes [rangeStart,rangeEnd) from idxBuf/midBuf by shifting the tail left
            template <typename IdxT, typename MidT>
            size_t shiftBufferTailLeft(CUDABuffer& idxBuf, CUDABuffer& midBuf,
                                        size_t oldSize, size_t rangeStart, size_t rangeEnd);
            // removes several ranges (sorted, non-overlapping) in one pass,
            // touching each surviving element once
            template <typename IdxT, typename MidT>
            size_t compactBufferMulti(CUDABuffer& idxBuf, CUDABuffer& midBuf, size_t oldSize,
                                       const std::vector<std::pair<size_t,size_t>>& removedRanges);

            // ---- query-time unit culling (cull.h) ----
            // Rebuilds the side's BoxBVH over its live units and re-uploads it.
            void refreshCull(JoinSide& s);
            // Uploads what insert/remove changed since the last sync; false
            // if the GPU copy cannot be patched (outgrew its reserve).
            bool syncCull(JoinSide& s);
            // Inserts/removes units in the side's BoxBVH (GPU sync is lazy).
            void cullInsertUnits(JoinSide& s, const std::vector<int>& unitIds);
            void cullRemoveObject(JoinSide& s, int id);
            void uploadGpuCull(GpuCullSide& side, const BoxBVH& bvh, const std::vector<AABB>& unitBoxes,
                               const std::vector<std::pair<size_t, size_t>>& edgeRange);
            CUDABuffer cullPrefixBuf1, cullBeginBuf1, cullPrefixBuf2, cullBeginBuf2;

            // One query's culling decision and result, filled step by step
            // in joinResident (query.cpp).
            struct CullPlan {
                bool doCull = false;          // cull in this query
                bool force = false;           // RTSJ_CULL_FORCE=1
                bool onGpu = false;           // GPU path (default) or CPU path (RTSJ_CULL_GPU=0)
                long long totalEdges = 0;     // edges of both sides before culling
                const char* offReason = "";   // why culling is off, for the log
                long long keptUnits1 = 0, keptUnits2 = 0, liveUnits1 = 0, liveUnits2 = 0;
                // per kept unit: ray-index prefix (prefix[0] = 0, back() = kept
                // edges) and first edge id; the GPU path keeps only back()
                std::vector<int> prefix1 = std::vector<int>(1, 0), begin1;
                std::vector<int> prefix2 = std::vector<int>(1, 0), begin2;
            };
            CullPlan decideCull(const JoinSide& A, const JoinSide& B);
            void syncCullIndexes(JoinSide& A, JoinSide& B, const CullPlan& plan);
            void runCullGpu(JoinSide& A, JoinSide& B, bool isSelfJoin, CullPlan& plan);
            void verifyGpuCull(JoinSide& A, JoinSide& B);
            void runCullCpu(const JoinSide& A, const JoinSide& B, bool isSelfJoin, CullPlan& plan);
            void applyCullToLaunch(JoinSide& A, JoinSide& B, CullPlan& plan);
            void logCull(const JoinSide& A, const JoinSide& B, const CullPlan& plan, double seconds);

            // ---- exact shared-vertex contacts (touch.h, RTSJ_TOUCH) ----
            // (A, B) object pairs sharing a vertex, merged into every query's
            // result; computed once per pair of indexes and kept up to date
            // by insert/remove
            std::vector<std::pair<int, int>> touchPairs;
            bool touchPairsValid = false, touchPairsSelf = false;
            void touchAddObject(JoinSide& s, int id, const TriangleMesh& m);
            void touchRemoveObjects(JoinSide& s, const std::vector<int>& ids);

            // ---- batch capacity ----
            // Batch capacity K* (paper Eq. kstar): minimizes the update cost
            // a + c'*K*tbar + d'*(N/K) together with the build's per-batch
            // term b1*(N/K) amortized over nU updates (0 = unbounded):
            // K* = sqrt((d' + b1/nU) N / (c' tbar)), clamped to [1, N].
            static int kStar(long long n, double tbar, double nU);
            // Eq. kstar-own: owned capacity of a partitioned object with p
            // pieces of mean tbar triangles, clamped to [1, p].
            static int ownedKStar(int p, double tbar, double nU);
            // Machine constants of Eq. kstar, per GPU (scripts/calibrate.sh).
            // RTSJ_KSTAR_C / RTSJ_KSTAR_D / RTSJ_KSTAR_B1 override the
            // defaults, calibrated on the RTX 4090 on generated scenes,
            // steady state (2026-10-20_calibration).
            struct MachineConstants {
                double c  = 4.55e-9;   // c': s/triangle rebuilt
                double d  = 2.28e-8;   // d': s/batch per update
                double b1 = 2.25e-5;   // b1: s/batch built
                double e  = 1.882e-4;  // e: s per new owned batch of an insert
                double delta = 1.0;    // tolerance of Eq. kstar-own (RTSJ_OWNED_DELTA)
            };
            static const MachineConstants& machineConstants();
            // A fixed-capacity grouper at K units per batch, under BATCH_TRIANGLE_CAP.
            SpatialGrouper makeGrouper(int capacity) const { return SpatialGrouper(capacity, BATCH_TRIANGLE_CAP); }
            // Raises the side's sbtCapacity to its largest realized batch and
            // rebuilds the SBT if it grew; called after every grouping.
            void growSbtCapacityIfNeeded(JoinSide& s, int realizedMaxLeafSize);
            // Last-resort cap on triangles per batch, bounding one batch's GAS
            // build memory; set far above real datasets so it never splits
            // batches in practice (buildBatchedGAS's memory-aware waves bound
            // memory across batches).
            long long BATCH_TRIANGLE_CAP = 500000000;
            // Memory feasibility of inserts (paper Sec. 3, "Memory
            // feasibility"); RTSJ_MEM_CAP=0 disables.
            bool memoryCapEnabled = true;

            // grow-only IAS build buffers (buildIAS) and the capacity of each compacted IAS
            CUDABuffer iasInstanceScratch, iasTempScratch, iasOutputScratch, iasSizeScratch;
            size_t iasInstanceScratchCap = 0, iasTempScratchCap = 0, iasOutputScratchCap = 0, iasSizeScratchCap = 0;
            std::map<const CUDABuffer*, size_t> iasCapacity;

            // ---- result pairs ----
            // [Adapted from Pierce] backing storage of the open-addressing hash
            // set (ResultMap.h). Sized for the expected number of UNIQUE pairs
            // at RESULT_HASH_LOAD_FACTOR; must be a power of 2 (probe masking).
            unsigned long long RESULT_HASH_TABLE_SIZE = 1ULL << 24; // 16.7M slots = 128MB
            static constexpr double RESULT_HASH_LOAD_FACTOR = 0.5;
            CUDABuffer resultHashTableBuffer;

            // compact list of unique pairs, appended at insert time
            // (recordResultPair); same capacity as the hash table
            CUDABuffer compactResultsBuffer;
            CUDABuffer compactCountBuffer;

            /*! (re)allocates and clears the hash table and compact list and
                wires them into launchParams */
            void allocResultPairs();

            /*! downloads the compact pair list as (setA id, setB id) pairs and
                frees the buffers; warns if the table was near full (overflowing
                pairs are dropped) */
            std::vector<std::pair<int,int>> retrieveAndFreeResultPairs();

    };



}
