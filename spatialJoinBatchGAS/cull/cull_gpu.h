#pragma once

// GPU unit culling (cull.h): one thread per unit against the other side's
// BoxBVH (cull()); then prefix sums build the raygen lookup table on the
// device.
//
// Table (read by culledEdgeId() in devicePrograms2.cu), kept units only, in
// unit order: prefix[k] = ray index of kept unit k's first edge, begin[k] =
// its first edge id in the side's edge buffer.
//
// Host-only types, so non-nvcc code can include this header.

#include <utility>
#include <vector>

namespace rtspatial3d {

    // RTSJ_CULL_GPU (default on; 0 = cull on the CPU, cull.h).
    bool cullGpuEnabledFromEnv();

    struct GpuBox { float lo[3], hi[3]; };
    struct GpuBvhNode { GpuBox box; int left, right, first, count; };

    // Device copy of one side's BoxBVH and per-unit edge ranges, plus the
    // per-query cull outputs.
    class GpuCullSide {
    public:
        GpuCullSide() = default;
        GpuCullSide(const GpuCullSide&) = delete;
        GpuCullSide& operator=(const GpuCullSide&) = delete;
        ~GpuCullSide();

        // Uploads this side's BoxBVH and per-unit box, first edge id and edge
        // count, replacing any previous upload.
        void upload(const std::vector<GpuBvhNode>& nodes, const std::vector<GpuBox>& items,
                    const std::vector<GpuBox>& unitBoxes, const std::vector<int>& edgeBegin,
                    const std::vector<int>& edgeCount);

        // Syncs the listed changed entries after BoxBVH::insert/remove.
        // Returns false if the tree outgrew the reserve (call upload()).
        bool updateTree(int numNodes, int numItems,
                        const std::vector<std::pair<int, GpuBvhNode>>& nodes,
                        const std::vector<std::pair<int, GpuBox>>& items);
        // After insert/remove: units [firstNewUnit, n) are new; every unit's
        // edge range is replaced (a remove shifts later units' edges).
        // Returns false if the units outgrew the reserve (call upload()).
        bool updateUnits(int firstNewUnit, const std::vector<GpuBox>& newBoxes,
                         const std::vector<int>& edgeBegin, const std::vector<int>& edgeCount);

        // Culls this side against other's BoxBVH and fills the tables.
        // Returns edges to trace; keptUnits = table length for raygen.
        long long cull(const GpuCullSide& other, int& keptUnits);


        int* devPrefix() const { return prefix; }
        int* devBegin() const { return compactBegin; }
        int numUnits() const { return n; }
        bool uploaded() const { return n > 0 || numNodes > 0; }

        // Per-unit traced edge counts of the last cull() (for verification).
        void downloadCounts(std::vector<int>& out) const;

    private:
        void release();
        long long scanAndCompact(int& keptUnits);
        GpuBvhNode* nodes = nullptr;
        GpuBox* items = nullptr;
        int numNodes = 0;
        int nodeCap = 0, itemCap = 0, unitCap = 0; // device capacities (upload() reserves room to grow)
        GpuBox* boxes = nullptr;
        int* begin = nullptr;
        int* count = nullptr;     // full edge count per unit
        // per query
        int* traced = nullptr;       // count if kept, else 0
        int* keptFlag = nullptr;
        int* fullPrefix = nullptr;   // n + 1: inclusive scan of traced, shifted
        int* pos = nullptr;          // n + 1: inclusive scan of keptFlag, shifted
        int* prefix = nullptr;       // compact tables (first keptUnits entries)
        int* compactBegin = nullptr;
        void* scanTemp = nullptr;
        size_t scanTempBytes = 0;
        int n = 0;
    };

} // namespace rtspatial3d
