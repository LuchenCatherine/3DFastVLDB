#pragma once

// Query-time culling of units (partition.h). Edge rays and triangles lie
// inside their unit's box, so a unit whose box overlaps no unit box of the
// other side can neither hit nor be hit: its edges are not traced. Exact;
// all units stay in the acceleration structures.
//
// Each side's unit boxes are indexed by a BoxBVH. Per query, units of one
// side are tested against the other side's BoxBVH (cullUnits).

#include "grouping/SpatialGrouper.h"

#include <vector>

namespace rtspatial3d {

    // Binary BVH over unit boxes (leaves of <= 4), supporting incremental
    // insert/remove for updates of either side.
    class BoxBVH {
    public:
        // Indexes boxes[i] for every i in ids (ids index into boxes).
        void build(const std::vector<AABB>& boxes, const std::vector<int>& ids);
        bool empty() const { return nodes.empty(); }
        // Does q overlap at least one indexed box?
        bool overlapsAny(const AABB& q) const;

        struct Node {
            AABB box;
            int left = -1, right = -1; // children; -1 for a leaf
            int first = 0, count = 0;  // leaf: range in items
        };
        // flat node/item arrays, e.g. for uploading to the GPU (cull_gpu.h)
        const std::vector<Node>& nodeArray() const { return nodes; }
        const std::vector<AABB>& itemArray() const { return items; }

        // Node/item indices an update changed or appended, for syncing the
        // GPU copy without a full re-upload.
        struct Update { std::vector<int> nodes, items; };
        // Adds boxes[k] for ids[k] (one object's units) as their own subtree,
        // grafted at the leaf reached by least surface-area growth (the leaf
        // becomes an internal node over old leaf + subtree). A single box is
        // appended to that leaf instead if it is non-full and last in items.
        void insert(const std::vector<AABB>& boxes, const std::vector<int>& ids, Update& up);
        // Empties unit id's box so it overlaps nothing; ancestors are not
        // shrunk (pruning gets looser, results stay exact).
        void remove(int id, Update& up);
        // Rebuild when depth nears the 64-entry traversal stacks or most
        // boxes are removed.
        bool needsRebuild() const { return maxDepth > 48 || 2 * removedItems > items.size(); }
        int depth() const { return maxDepth; }

    private:
        std::vector<Node> nodes;
        std::vector<AABB> items;       // leaf boxes, in node order
        std::vector<int> itemId;       // id of each item
        std::vector<int> idItem;       // item of each id (-1: none)
        int maxDepth = 0;              // root = depth 0
        size_t removedItems = 0;
        int buildNode(std::vector<std::pair<AABB, int>>& work, int b, int e, int depth);
    };

    // RTSJ_CULL (default on; 0 disables): query-time unit culling.
    bool cullEnabledFromEnv();

    // keep[k] = boxes[ids[k]] overlaps some box in other. OpenMP-parallel.
    std::vector<char> cullUnits(const std::vector<AABB>& boxes, const std::vector<int>& ids, const BoxBVH& other);

} // namespace rtspatial3d
