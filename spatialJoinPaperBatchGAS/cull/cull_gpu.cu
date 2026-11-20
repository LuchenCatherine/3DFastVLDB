// CUDA kernels and host code for GPU unit culling (see cull_gpu.h).

#include "cull/cull_gpu.h"

#include <cub/cub.cuh>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <vector>

#define CULL_CUDA_CHECK(call)                                                           \
    do {                                                                                \
        cudaError_t err_ = (call);                                                      \
        if (err_ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "cull_gpu: %s failed: %s\n", #call, cudaGetErrorString(err_)); \
            std::exit(2);                                                               \
        }                                                                               \
    } while (0)

namespace rtspatial3d {

    namespace {

        __device__ __forceinline__ bool overlap(const GpuBox& a, const GpuBox& b)
        {
            for (int d = 0; d < 3; d++)
                if (a.hi[d] < b.lo[d] || b.hi[d] < a.lo[d]) return false;
            return true;
        }

        // Same traversal as BoxBVH::overlapsAny (cull.cpp): explicit stack,
        // stop at the first overlapping leaf box.
        __global__ void cullKernel(const GpuBox* __restrict__ unitBoxes, const int* __restrict__ edgeCount, int n,
                                   const GpuBvhNode* __restrict__ nodes, int numNodes, const GpuBox* __restrict__ items,
                                   int* __restrict__ traced, int* __restrict__ keptFlag)
        {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            const GpuBox q = unitBoxes[i];
            bool hit = false;
            if (numNodes > 0) {
                int stack[64];
                int sp = 0;
                stack[sp++] = 0;
                while (sp > 0 && !hit) {
                    const GpuBvhNode nd = nodes[stack[--sp]];
                    if (!overlap(nd.box, q)) continue;
                    if (nd.left < 0) {
                        for (int k = nd.first; k < nd.first + nd.count; k++)
                            if (overlap(items[k], q)) { hit = true; break; }
                    } else {
                        stack[sp++] = nd.left;
                        stack[sp++] = nd.right;
                    }
                }
            }
            traced[i] = hit ? edgeCount[i] : 0;
            keptFlag[i] = (hit && edgeCount[i] > 0) ? 1 : 0; // edgeless (e.g. removed) units occupy no table slot
        }

        // Kept unit i goes to slot pos[i] (exclusive scan of keptFlag) of the
        // compact tables; fullPrefix[i] = edges of kept units before i.
        __global__ void compactKernel(const int* __restrict__ keptFlag, const int* __restrict__ pos,
                                      const int* __restrict__ fullPrefix, const int* __restrict__ begin, int n,
                                      int* __restrict__ prefix, int* __restrict__ compactBegin)
        {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n || !keptFlag[i]) return;
            prefix[pos[i]] = fullPrefix[i];
            compactBegin[pos[i]] = begin[i];
        }


    } // namespace

    bool cullGpuEnabledFromEnv()
    {
        const char* e = std::getenv("RTSJ_CULL_GPU");
        return !(e && std::atoi(e) == 0);
    }

    GpuCullSide::~GpuCullSide() { release(); }

    void GpuCullSide::release()
    {
        void* ptrs[] = {nodes, items, boxes, begin, count, traced, fullPrefix, keptFlag, pos, prefix, compactBegin, scanTemp};
        for (void* p : ptrs) if (p) cudaFree(p);
        nodes = nullptr; items = nullptr; boxes = nullptr;
        begin = count = traced = fullPrefix = keptFlag = pos = prefix = compactBegin = nullptr;
        scanTemp = nullptr; scanTempBytes = 0; n = 0; numNodes = 0;
        nodeCap = itemCap = unitCap = 0;
    }

    namespace {
        // uploads the (index, value) entries, one copy per run of consecutive indices
        template <typename T>
        void uploadEntries(T* dev, const std::vector<std::pair<int, T>>& entries)
        {
            std::vector<std::pair<int, T>> e(entries);
            std::stable_sort(e.begin(), e.end(), [](const std::pair<int, T>& a, const std::pair<int, T>& b) { return a.first < b.first; });
            std::vector<T> run;
            for (size_t i = 0; i < e.size();) {
                size_t j = i;
                run.clear();
                while (j < e.size() && e[j].first == e[i].first + (int)(j - i)) run.push_back(e[j++].second);
                // a repeated index (updated twice): keep the last value
                while (j < e.size() && e[j].first < e[i].first + (int)run.size()) { run[e[j].first - e[i].first] = e[j].second; j++; }
                CULL_CUDA_CHECK(cudaMemcpy(dev + e[i].first, run.data(), run.size() * sizeof(T), cudaMemcpyHostToDevice));
                i = j;
            }
        }

        template <typename T>
        T* allocUpload(const std::vector<T>& v, int cap)
        {
            T* d = nullptr;
            CULL_CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(1, (size_t)cap) * sizeof(T)));
            if (!v.empty()) CULL_CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
            return d;
        }

        inline int withReserve(size_t n) { return (int)(n + n / 2 + 1024); }
    } // namespace

    void GpuCullSide::upload(const std::vector<GpuBvhNode>& nodeArr, const std::vector<GpuBox>& itemArr,
                             const std::vector<GpuBox>& unitBoxes, const std::vector<int>& edgeBegin,
                             const std::vector<int>& edgeCount)
    {
        release();
        n = (int)unitBoxes.size();
        numNodes = (int)nodeArr.size();
        // room for incremental inserts (updateTree/updateUnits)
        nodeCap = withReserve(nodeArr.size());
        itemCap = withReserve(itemArr.size());
        unitCap = withReserve(unitBoxes.size());
        nodes = allocUpload(nodeArr, nodeCap);
        items = allocUpload(itemArr, itemCap);
        boxes = allocUpload(unitBoxes, unitCap);
        begin = allocUpload(edgeBegin, unitCap);
        count = allocUpload(edgeCount, unitCap);
        const size_t m = (size_t)unitCap;
        CULL_CUDA_CHECK(cudaMalloc(&traced, m * sizeof(int)));
        CULL_CUDA_CHECK(cudaMalloc(&keptFlag, m * sizeof(int)));
        CULL_CUDA_CHECK(cudaMalloc(&fullPrefix, (m + 1) * sizeof(int)));
        CULL_CUDA_CHECK(cudaMalloc(&pos, (m + 1) * sizeof(int)));
        CULL_CUDA_CHECK(cudaMalloc(&prefix, (m + 1) * sizeof(int)));
        CULL_CUDA_CHECK(cudaMalloc(&compactBegin, m * sizeof(int)));
        CULL_CUDA_CHECK(cudaMemset(fullPrefix, 0, sizeof(int)));
        CULL_CUDA_CHECK(cudaMemset(pos, 0, sizeof(int)));
        // scan temp storage sized once for the capacity, reused by every cull()
        CULL_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, scanTempBytes, traced, fullPrefix + 1, (int)m));
        CULL_CUDA_CHECK(cudaMalloc(&scanTemp, std::max<size_t>(1, scanTempBytes)));
    }

    bool GpuCullSide::updateTree(int newNumNodes, int numItems,
                                 const std::vector<std::pair<int, GpuBvhNode>>& nodeEntries,
                                 const std::vector<std::pair<int, GpuBox>>& itemEntries)
    {
        if (newNumNodes > nodeCap || numItems > itemCap) return false;
        uploadEntries(nodes, nodeEntries);
        uploadEntries(items, itemEntries);
        numNodes = newNumNodes;
        return true;
    }

    bool GpuCullSide::updateUnits(int firstNewUnit, const std::vector<GpuBox>& newBoxes,
                                  const std::vector<int>& edgeBegin, const std::vector<int>& edgeCount)
    {
        const int newN = (int)edgeBegin.size();
        if (newN > unitCap || firstNewUnit + (int)newBoxes.size() != newN) return false;
        if (!newBoxes.empty())
            CULL_CUDA_CHECK(cudaMemcpy(boxes + firstNewUnit, newBoxes.data(), newBoxes.size() * sizeof(GpuBox), cudaMemcpyHostToDevice));
        if (newN > 0) {
            CULL_CUDA_CHECK(cudaMemcpy(begin, edgeBegin.data(), newN * sizeof(int), cudaMemcpyHostToDevice));
            CULL_CUDA_CHECK(cudaMemcpy(count, edgeCount.data(), newN * sizeof(int), cudaMemcpyHostToDevice));
        }
        n = newN;
        return true;
    }

    long long GpuCullSide::cull(const GpuCullSide& other, int& keptUnits)
    {
        keptUnits = 0;
        if (n == 0) return 0;
        const int block = 256, grid = (n + block - 1) / block;
        cullKernel<<<grid, block>>>(boxes, count, n, other.nodes, other.numNodes, other.items, traced, keptFlag);
        CULL_CUDA_CHECK(cudaGetLastError());
        return scanAndCompact(keptUnits);
    }

    long long GpuCullSide::scanAndCompact(int& keptUnits)
    {
        const int block = 256, grid = (n + block - 1) / block;
        // fullPrefix[i+1] = traced edges of units 0..i, pos[i+1] = kept units among 0..i
        size_t bytes = scanTempBytes;
        CULL_CUDA_CHECK(cub::DeviceScan::InclusiveSum(scanTemp, bytes, traced, fullPrefix + 1, n));
        bytes = scanTempBytes;
        CULL_CUDA_CHECK(cub::DeviceScan::InclusiveSum(scanTemp, bytes, keptFlag, pos + 1, n));
        compactKernel<<<grid, block>>>(keptFlag, pos, fullPrefix, begin, n, prefix, compactBegin);
        CULL_CUDA_CHECK(cudaGetLastError());
        int edges = 0, kept = 0;
        CULL_CUDA_CHECK(cudaMemcpy(&edges, fullPrefix + n, sizeof(int), cudaMemcpyDeviceToHost));
        CULL_CUDA_CHECK(cudaMemcpy(&kept, pos + n, sizeof(int), cudaMemcpyDeviceToHost));
        keptUnits = kept;
        return edges;
    }

    void GpuCullSide::downloadCounts(std::vector<int>& out) const
    {
        out.assign(n, 0);
        if (n > 0) CULL_CUDA_CHECK(cudaMemcpy(out.data(), traced, n * sizeof(int), cudaMemcpyDeviceToHost));
    }

} // namespace rtspatial3d
