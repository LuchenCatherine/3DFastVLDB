// CPU unit culling: BoxBVH build/update and the per-unit and tree-vs-tree
// cull passes (see cull.h).

#include "cull/cull.h"

#include <algorithm>
#include <cstdlib>
#include <omp.h>

namespace rtspatial3d {

    static bool overlap(const AABB& a, const AABB& b)
    {
        for (int d = 0; d < 3; d++)
            if (a.maxC[d] < b.minC[d] || b.maxC[d] < a.minC[d]) return false;
        return true;
    }

    // Median split on the longest centroid axis; leaves hold <= 4 boxes.
    // Unit counts are modest, so a plain O(n log n) build suffices.
    int BoxBVH::buildNode(std::vector<std::pair<AABB, int>>& work, int b, int e, int depth)
    {
        const int idx = (int)nodes.size();
        nodes.emplace_back();
        maxDepth = std::max(maxDepth, depth);
        AABB box, centers;
        for (int i = b; i < e; i++) {
            box.expand(work[i].first);
            AABB c;
            for (int d = 0; d < 3; d++) c.minC[d] = c.maxC[d] = work[i].first.center(d);
            centers.expand(c);
        }
        nodes[idx].box = box;
        if (e - b <= 4) {
            nodes[idx].first = (int)items.size();
            nodes[idx].count = e - b;
            for (int i = b; i < e; i++) { items.push_back(work[i].first); itemId.push_back(work[i].second); }
            return idx;
        }
        int axis = 0;
        for (int d = 1; d < 3; d++)
            if (centers.extent(d) > centers.extent(axis)) axis = d;
        const int mid = (b + e) / 2;
        std::nth_element(work.begin() + b, work.begin() + mid, work.begin() + e,
                         [axis](const std::pair<AABB, int>& x, const std::pair<AABB, int>& y) {
                             return x.first.center(axis) < y.first.center(axis);
                         });
        const int l = buildNode(work, b, mid, depth + 1);
        const int r = buildNode(work, mid, e, depth + 1);
        nodes[idx].left = l;
        nodes[idx].right = r;
        return idx;
    }

    void BoxBVH::build(const std::vector<AABB>& boxes, const std::vector<int>& ids)
    {
        nodes.clear();
        items.clear();
        itemId.clear();
        idItem.clear();
        maxDepth = 0;
        removedItems = 0;
        if (ids.empty()) return;
        std::vector<std::pair<AABB, int>> work;
        work.reserve(ids.size());
        for (int i : ids) work.emplace_back(boxes[i], i);
        nodes.reserve(2 * ids.size() / 4 + 8);
        items.reserve(ids.size());
        itemId.reserve(ids.size());
        buildNode(work, 0, (int)work.size(), 0);
        int maxId = -1;
        for (int i : ids) maxId = std::max(maxId, i);
        idItem.assign(maxId + 1, -1);
        for (int k = 0; k < (int)itemId.size(); k++) idItem[itemId[k]] = k;
    }

    void BoxBVH::insert(const std::vector<AABB>& boxes, const std::vector<int>& ids, Update& up)
    {
        if (ids.empty()) return;
        auto area = [](const AABB& b) { return b.valid() ? b.surfaceArea() : 0.0f; };
        auto mapIds = [&]() {
            int maxId = -1;
            for (int i : ids) maxId = std::max(maxId, i);
            if (maxId >= (int)idItem.size()) idItem.resize(maxId + 1, -1);
        };
        if (nodes.empty()) { // nothing indexed yet: this subtree is the tree
            std::vector<int> local(ids.size());
            for (size_t k = 0; k < ids.size(); k++) local[k] = (int)k;
            build(boxes, local);
            for (int& id : itemId) id = ids[id];
            idItem.assign(0, -1);
            mapIds();
            for (int k = 0; k < (int)itemId.size(); k++) idItem[itemId[k]] = k;
            for (int n = 0; n < (int)nodes.size(); n++) up.nodes.push_back(n);
            for (int k = 0; k < (int)items.size(); k++) up.items.push_back(k);
            return;
        }
        mapIds();
        // the new object's own subtree
        BoxBVH sub;
        {
            std::vector<int> local(ids.size());
            for (size_t k = 0; k < ids.size(); k++) local[k] = (int)k;
            sub.build(boxes, local);
        }
        const AABB sb = sub.nodes[0].box;
        // descend with least surface-area growth, expanding the path
        int x = 0, depth = 0;
        while (nodes[x].left >= 0) {
            nodes[x].box.expand(sb);
            up.nodes.push_back(x);
            const int l = nodes[x].left, r = nodes[x].right;
            AABB ul = nodes[l].box, ur = nodes[r].box;
            ul.expand(sb);
            ur.expand(sb);
            // least growth; ties (e.g. sb inside both children) go to the tighter child
            const double gl = area(ul) - area(nodes[l].box), gr = area(ur) - area(nodes[r].box);
            x = (gl < gr || (gl == gr && area(nodes[l].box) <= area(nodes[r].box))) ? l : r;
            depth++;
        }
        // one box into a non-full leaf at the end of the item array: append
        if (ids.size() == 1 && nodes[x].count < 4 && nodes[x].first + nodes[x].count == (int)items.size()) {
            items.push_back(boxes[0]);
            itemId.push_back(ids[0]);
            idItem[ids[0]] = (int)items.size() - 1;
            nodes[x].count++;
            nodes[x].box.expand(sb);
            up.nodes.push_back(x);
            up.items.push_back((int)items.size() - 1);
            return;
        }
        // append the subtree (child/item indices shifted) ...
        const int nodeOff = (int)nodes.size(), itemOff = (int)items.size();
        for (Node n : sub.nodes) {
            if (n.left >= 0) { n.left += nodeOff; n.right += nodeOff; }
            else n.first += itemOff;
            up.nodes.push_back((int)nodes.size());
            nodes.push_back(n);
        }
        for (size_t k = 0; k < sub.items.size(); k++) {
            const int id = ids[sub.itemId[k]];
            idItem[id] = (int)items.size();
            up.items.push_back((int)items.size());
            items.push_back(sub.items[k]);
            itemId.push_back(id);
        }
        // ... and turn leaf x into an internal node over (old leaf, subtree)
        const int copy = (int)nodes.size();
        nodes.push_back(nodes[x]);
        up.nodes.push_back(copy);
        nodes[x].left = copy;
        nodes[x].right = nodeOff;
        nodes[x].first = nodes[x].count = 0;
        nodes[x].box = nodes[copy].box;
        nodes[x].box.expand(sb);
        up.nodes.push_back(x);
        maxDepth = std::max(maxDepth, depth + 1 + sub.maxDepth);
    }

    void BoxBVH::remove(int id, Update& up)
    {
        if (id < 0 || id >= (int)idItem.size() || idItem[id] < 0) return;
        const int k = idItem[id];
        items[k] = AABB(); // never-expanded box: min > max, overlaps nothing
        idItem[id] = -1;
        removedItems++;
        up.items.push_back(k);
    }

    bool BoxBVH::overlapsAny(const AABB& q) const
    {
        if (nodes.empty()) return false;
        int stack[64];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const Node& n = nodes[stack[--sp]];
            if (!overlap(n.box, q)) continue;
            if (n.left < 0) {
                for (int i = n.first; i < n.first + n.count; i++)
                    if (overlap(items[i], q)) return true;
            } else {
                stack[sp++] = n.left;
                stack[sp++] = n.right;
            }
        }
        return false;
    }

    bool cullEnabledFromEnv()
    {
        const char* e = std::getenv("RTSJ_CULL");
        return !(e && std::atoi(e) == 0);
    }

    std::vector<char> cullUnits(const std::vector<AABB>& boxes, const std::vector<int>& ids, const BoxBVH& other)
    {
        std::vector<char> keep(ids.size(), 0);
        #pragma omp parallel for schedule(dynamic, 256)
        for (long k = 0; k < (long)ids.size(); k++)
            keep[k] = other.overlapsAny(boxes[ids[k]]) ? 1 : 0;
        return keep;
    }

} // namespace rtspatial3d
