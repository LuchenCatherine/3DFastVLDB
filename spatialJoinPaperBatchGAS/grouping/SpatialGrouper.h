#pragma once

// SpatialGrouper: groups units (AABB + triangle count) into leaves; each leaf
// is one batch sharing a single GAS. bulkLoad() is a recursive binned-SAH
// split until every leaf holds <= K units (the batch capacity) and <= the
// triangle cap; insert()/remove() update one leaf at a time, R-tree style.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rtspatial3d {

struct AABB {
    // Never-expanded box: min=+max/max=-max, so min>max marks it invalid.
    float minC[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                     std::numeric_limits<float>::max()};
    float maxC[3] = {-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                     -std::numeric_limits<float>::max()};

    // True once at least one box has been expanded into this one.
    bool valid() const noexcept {
        return minC[0] <= maxC[0] && minC[1] <= maxC[1] && minC[2] <= maxC[2];
    }
    // Grows this box to also contain b.
    void expand(const AABB& b) noexcept {
        if (!b.valid()) return;
        if (!valid()) { *this = b; return; }
        for (int a = 0; a < 3; ++a) {
            minC[a] = std::min(minC[a], b.minC[a]);
            maxC[a] = std::max(maxC[a], b.maxC[a]);
        }
    }
    // Midpoint along axis a.
    float center(int a) const noexcept { return valid() ? (minC[a] + maxC[a]) * 0.5f : 0.0f; }
    // Length along axis a.
    float extent(int a) const noexcept { return valid() ? std::max(0.0f, maxC[a] - minC[a]) : 0.0f; }
    // Surface area: the SAH cost metric used throughout.
    double surfaceArea() const noexcept {
        if (!valid()) return 0.0;
        const double x = extent(0), y = extent(1), z = extent(2);
        return 2.0 * (x*y + y*z + z*x);
    }
    // Box volume.
    double volume() const noexcept {
        return valid() ? static_cast<double>(extent(0))*extent(1)*extent(2) : 0.0;
    }
};

class SpatialGrouper {
public:
    struct Leaf {
        AABB bbox;
        std::vector<int> objectIndices;
        long long triangleCount = 0;
        // >= 0: leaf holds only units of this one partitioned object, and
        // insert() never adds other units to it. -1: shared leaf.
        int owner = -1;
        // Application group (see RTSJ_GROUP_BY_PREFIX): a leaf holds units of
        // one group only, so adding/removing a group never touches another
        // group's leaves. -1: ungrouped (default).
        int group = -1;
        Leaf() = default;
        // NSDMI breaks aggregate init in C++11; this ctor keeps Leaf{...} working.
        Leaf(const AABB& b, std::vector<int> ids, long long t, int o = -1, int g = -1)
            : bbox(b), objectIndices(std::move(ids)), triangleCount(t), owner(o), group(g) {}
    };

    std::vector<Leaf> leaves;
    int leafCapacity = 256;              // K: max units per leaf (-1 = unbounded)
    long long leafTriangleCapacity = -1; // max triangles per leaf (-1 = unbounded)

    SpatialGrouper() : SpatialGrouper(256, 1000000) {}
    explicit SpatialGrouper(int capacity, long long triCap = -1)
        : leafCapacity(capacity), leafTriangleCapacity(triCap) {
        if (capacity == 0 || capacity < -1 || triCap == 0 || triCap < -1)
            throw std::invalid_argument("capacities must be -1 or positive");
    }

    // Groups every object from scratch, discarding any prior state.
    void bulkLoad(const std::vector<AABB>& boxes, const std::vector<long long>& tris) {
        validate(boxes, tris); leaves.clear();
        if (boxes.empty()) return;
        std::vector<int> ids(boxes.size()); std::iota(ids.begin(), ids.end(), 0);
        scene_ = bounds(ids, boxes); sceneArea_ = std::max(scene_.surfaceArea(), kEps);
        auto groups = build(ids, boxes, tris);
        leaves.reserve(groups.size());
        for (auto& g : groups) leaves.push_back(asLeaf(std::move(g)));
    }

    // Takes leaves grouped elsewhere (e.g. per-object batching in
    // buildBatchedGAS) and sets the scene state bulkLoad would.
    void adoptLeaves(const std::vector<AABB>& boxes, const std::vector<long long>& tris,
                     std::vector<Leaf> grouped) {
        validate(boxes, tris); leaves = std::move(grouped);
        if (boxes.empty()) return;
        std::vector<int> ids(boxes.size()); std::iota(ids.begin(), ids.end(), 0);
        scene_ = bounds(ids, boxes); sceneArea_ = std::max(scene_.surfaceArea(), kEps);
    }

    // Adds one unit to the best leaf (chooseLeaf) and re-splits that leaf if
    // it overflows. Returns the indices of all leaves to rebuild.
    std::vector<int> insert(int id, const AABB& box, long long triCount,
                            const std::vector<AABB>& boxes,
                            const std::vector<long long>& tris, int group = -1) {
        checkSizes(boxes, tris); // the new box is checked below; the rest were checked on entry
        if (id < 0 || static_cast<std::size_t>(id) >= boxes.size())
            throw std::out_of_range("SpatialGrouper::insert: object index out of range");
        if (!box.valid() || triCount < 0)
            throw std::invalid_argument("SpatialGrouper::insert: invalid object");
        if (!sameBox(box, boxes[id]) || triCount != tris[id])
            throw std::invalid_argument("SpatialGrouper::insert: object arguments disagree with indexed arrays");
        if (leaves.empty()) {
            leaves.push_back(Leaf{box, {id}, triCount, -1, group}); scene_ = box;
            sceneArea_ = std::max(box.surfaceArea(), kEps); return {0};
        }
        if (leafCapacity == 1) {
            leaves.push_back(Leaf{box, {id}, triCount, -1, group}); scene_.expand(box);
            sceneArea_ = std::max(scene_.surfaceArea(), kEps);
            return {static_cast<int>(leaves.size()-1)};
        }
        const int dst = chooseLeaf(box, triCount, group);
        if (dst < 0) { // no shared leaf of this group (all owned, or a new group): start one
            leaves.push_back(Leaf{box, {id}, triCount, -1, group}); scene_.expand(box);
            sceneArea_ = std::max(scene_.surfaceArea(), kEps);
            return {static_cast<int>(leaves.size()-1)};
        }
        auto ids = leaves[dst].objectIndices; ids.push_back(id);
        scene_.expand(box); sceneArea_ = std::max(scene_.surfaceArea(), kEps);
        auto groups = build(ids, boxes, tris);
        std::vector<int> changed{dst}; leaves[dst] = asLeaf(std::move(groups[0])); leaves[dst].group = group;
        for (std::size_t i = 1; i < groups.size(); ++i) {
            leaves.push_back(asLeaf(std::move(groups[i]))); leaves.back().group = group;
            changed.push_back(static_cast<int>(leaves.size()-1));
        }
        return changed;
    }

    // changed: leaves to rebuild; removed: leaves to free; movedFrom/movedTo:
    // the swap-erase to mirror in any array indexed like leaves.
    struct RemoveResult {
        std::vector<int> changed;
        std::vector<int> removed;
        int movedFrom = -1, movedTo = -1;
    };

    // Removes id from its leaf; drops the leaf if empty (shrunken leaves are
    // not merged back). leafHint is checked first; a stale hint falls back
    // to scanning every leaf.
    RemoveResult remove(int id, const std::vector<AABB>& boxes, const std::vector<long long>& tris,
                        int leafHint = -1) {
        checkSizes(boxes, tris); // every indexed box was checked on entry
        RemoveResult r;
        int src = -1;
        if (leafHint >= 0 && leafHint < static_cast<int>(leaves.size())) {
            const auto& ids = leaves[leafHint].objectIndices;
            if (std::find(ids.begin(), ids.end(), id) != ids.end()) src = leafHint;
        }
        for (int i = 0; src < 0 && i < static_cast<int>(leaves.size()); ++i) {
            const auto& ids = leaves[i].objectIndices;
            if (std::find(ids.begin(), ids.end(), id) != ids.end()) { src = i; break; }
        }
        if (src < 0) throw std::out_of_range("SpatialGrouper::remove: object not found in any leaf");

        auto remaining = leaves[src].objectIndices;
        remaining.erase(std::remove(remaining.begin(), remaining.end(), id), remaining.end());

        if (remaining.empty()) {
            dropLeaf(src, r);
            return r;
        }

        const int owner = leaves[src].owner, group = leaves[src].group;
        leaves[src] = asLeaf(piece(std::move(remaining), boxes, tris));
        leaves[src].owner = owner; leaves[src].group = group;
        r.changed.push_back(src);
        return r;
    }

    // Drops a whole owned leaf in O(1) when all its units go at once,
    // instead of an O(leaf size) remove() per unit.
    RemoveResult dropOwnedLeaf(int idx) {
        if (idx < 0 || idx >= static_cast<int>(leaves.size()) || leaves[idx].owner < 0)
            throw std::out_of_range("SpatialGrouper::dropOwnedLeaf: not an owned leaf");
        RemoveResult r;
        dropLeaf(idx, r);
        return r;
    }

private:
    static constexpr double kEps = 1e-20;
    struct Piece { std::vector<int> ids; AABB box; long long tris = 0; };
    struct Bin { AABB box; long long tris = 0; int count = 0; };
    struct Split {
        int axis = -1, boundary = -1; float lo = 0, span = 0;
        double cost = std::numeric_limits<double>::infinity();
        bool valid() const noexcept { return axis >= 0; }
        // Same NSDMI/aggregate issue as Leaf.
        Split() = default;
        Split(int a, int b, float l, float s, double c)
            : axis(a), boundary(b), lo(l), span(s), cost(c) {}
    };
    static constexpr int kSahBins = 16;
    // chooseLeaf()'s per-triangle tie-break weight on top of surface-area growth
    static constexpr double kRebuildCostPerTriangle = 1.0e-5;
    AABB scene_;
    double sceneArea_ = 1.0;

    // Checks every box/count. O(N): bulkLoad/adoptLeaves only, never on the
    // per-unit insert/remove path.
    static void validate(const std::vector<AABB>& b, const std::vector<long long>& t) {
        checkSizes(b, t);
        for (std::size_t i=0; i<b.size(); ++i)
            if (!b[i].valid() || t[i] < 0) throw std::invalid_argument("invalid AABB or triangle count");
    }
    static void checkSizes(const std::vector<AABB>& b, const std::vector<long long>& t) {
        if (b.size() != t.size()) throw std::invalid_argument("AABB/count size mismatch");
    }
    // Exact per-axis equality check between two boxes.
    static bool sameBox(const AABB& a, const AABB& b) noexcept {
        for (int axis = 0; axis < 3; ++axis)
            if (a.minC[axis] != b.minC[axis] || a.maxC[axis] != b.maxC[axis]) return false;
        return true;
    }
    // Union bounding box of the given object ids.
    static AABB bounds(const std::vector<int>& ids, const std::vector<AABB>& b) {
        AABB x; for (int id: ids) x.expand(b[id]); return x;
    }
    // Total triangle count of the given object ids.
    static long long triSum(const std::vector<int>& ids, const std::vector<long long>& t) {
        long long x=0; for (int id:ids) x += t[id]; return x;
    }
    // Builds a Piece (box + triangle sum + ids) for a set of object ids.
    Piece piece(std::vector<int> ids, const std::vector<AABB>& b,
                const std::vector<long long>& t) const {
        Piece p; p.box=bounds(ids,b); p.tris=triSum(ids,t); p.ids=std::move(ids); return p;
    }
    // Converts a Piece to the public Leaf representation.
    static Leaf asLeaf(Piece&& p) { return Leaf{p.box, std::move(p.ids), p.tris}; }
    // Whether n units / t triangles exceed capacity. A lone unit never does,
    // since it cannot be split further.
    bool overLimit(std::size_t n, long long t) const {
        if (n <= 1) return false;
        return (leafCapacity > 0 && n > static_cast<std::size_t>(leafCapacity)) ||
               (leafTriangleCapacity > 0 && t > leafTriangleCapacity);
    }
    // Maps a coordinate to one of sahBins buckets along the current axis.
    int bin(float c, float lo, float span) const {
        if (!(span > 0)) return 0;
        int b=static_cast<int>(((static_cast<double>(c)-lo)/span)*kSahBins);
        return std::max(0,std::min(kSahBins-1,b));
    }

    // Binned SAH over unit centers on each axis: prefix/suffix sweeps give
    // every split's cost = area(L)*w(L) + area(R)*w(R), with weight
    // max(triangles, units). Returns the cheapest (invalid if all degenerate).
    Split bestSplit(const std::vector<int>& ids, const std::vector<AABB>& boxes,
                    const std::vector<long long>& tris) const {
        Split best;
        for (int a=0;a<3;++a) {
            float lo=std::numeric_limits<float>::max(), hi=-lo;
            for(int id:ids){lo=std::min(lo,boxes[id].center(a));hi=std::max(hi,boxes[id].center(a));}
            const float span=hi-lo; if (!(span>0)) continue;
            std::vector<Bin> bs(kSahBins);
            for(int id:ids){auto& x=bs[bin(boxes[id].center(a),lo,span)];x.box.expand(boxes[id]);x.tris+=tris[id];++x.count;}
            std::vector<AABB> lb(kSahBins),rb(kSahBins);
            std::vector<long long> lt(kSahBins),rt(kSahBins);
            std::vector<int> ln(kSahBins),rn(kSahBins);
            AABB box; long long ts=0; int ns=0;
            for(int i=0;i<kSahBins;++i){box.expand(bs[i].box);ts+=bs[i].tris;ns+=bs[i].count;lb[i]=box;lt[i]=ts;ln[i]=ns;}
            box=AABB{};ts=0;ns=0;
            for(int i=kSahBins-1;i>=0;--i){box.expand(bs[i].box);ts+=bs[i].tris;ns+=bs[i].count;rb[i]=box;rt[i]=ts;rn[i]=ns;}
            for(int s=0;s<kSahBins-1;++s){
                if(!ln[s]||!rn[s+1])continue;
                const double lw=std::max<long long>(lt[s],ln[s]), rw=std::max<long long>(rt[s+1],rn[s+1]);
                const double cost=lb[s].surfaceArea()*lw+rb[s+1].surfaceArea()*rw;
                if(cost<best.cost)best=Split{a,s,lo,span,cost};
            }
        }
        return best;
    }

    // Splits ids by s's bin boundary. If either side would be empty, falls
    // back to a greedy triangle-weight balance (heaviest first), then to a
    // plain halving, so recursion always makes progress.
    std::pair<std::vector<int>,std::vector<int>> divide(
        const std::vector<int>& ids, const Split& s, const std::vector<AABB>& boxes,
        const std::vector<long long>& tris) const {
        std::vector<int> l,r;
        if(s.valid())for(int id:ids)(bin(boxes[id].center(s.axis),s.lo,s.span)<=s.boundary?l:r).push_back(id);
        if(!l.empty()&&!r.empty())return{std::move(l),std::move(r)};
        auto sorted=ids;
        std::stable_sort(sorted.begin(),sorted.end(),[&](int a,int b){return tris[a]!=tris[b]?tris[a]>tris[b]:a<b;});
        long long lw=0,rw=0;
        for(int id:sorted){
            long long w=std::max(1LL,tris[id]);
            if(l.empty() || (!r.empty() && lw<=rw)){l.push_back(id);lw+=w;}
            else{r.push_back(id);rw+=w;}
        }
        if(l.empty()||r.empty()){auto m=sorted.begin()+sorted.size()/2;l.assign(sorted.begin(),m);r.assign(m,sorted.end());}
        return{std::move(l),std::move(r)};
    }

    // Recursive SAH split until every piece is within capacity.
    std::vector<Piece> build(const std::vector<int>& ids,const std::vector<AABB>& boxes,
                             const std::vector<long long>& tris) const {
        if(ids.empty())return{};
        if(!overLimit(ids.size(),triSum(ids,tris)))return{piece(ids,boxes,tris)};
        auto halves=divide(ids,bestSplit(ids,boxes,tris),boxes,tris);
        auto l=build(halves.first,boxes,tris),r=build(halves.second,boxes,tris);
        l.reserve(l.size()+r.size());for(auto&x:r)l.push_back(std::move(x));return l;
    }
    // O(1) swap-with-last erase; records movedFrom/movedTo for callers'
    // parallel arrays (e.g. per-leaf GPU buffers).
    void dropLeaf(int idx, RemoveResult& r) {
        const int last = static_cast<int>(leaves.size()) - 1;
        r.removed.push_back(idx);
        if (idx != last) {
            leaves[idx] = std::move(leaves[last]);
            r.movedFrom = last; r.movedTo = idx;
        }
        leaves.pop_back();
    }
    // R-tree style: picks the shared leaf of the same group with the least
    // surface-area growth (+ a small per-triangle term); overflowing leaves
    // are heavily penalized. Ties: smaller union, then fewer triangles.
    // Returns -1 if no eligible leaf exists.
    int chooseLeaf(const AABB& b,long long t,int group) const {
        int best=-1;double score=std::numeric_limits<double>::infinity(),area=score;long long bt=std::numeric_limits<long long>::max();
        for(int i=0;i<static_cast<int>(leaves.size());++i){
            if(leaves[i].owner>=0)continue; // owned leaves take no other objects
            if(leaves[i].group!=group)continue;         // nor do another group's leaves
            AABB u=leaves[i].bbox;u.expand(b);long long nt=leaves[i].triangleCount+t;
            double s=u.surfaceArea()-leaves[i].bbox.surfaceArea()+kRebuildCostPerTriangle*t;
            if(overLimit(leaves[i].objectIndices.size()+1,nt))s+=sceneArea_*1e6; // overflow: last resort only
            if(s<score||(s==score&&u.surfaceArea()<area)||(s==score&&u.surfaceArea()==area&&leaves[i].triangleCount<bt)){best=i;score=s;area=u.surfaceArea();bt=leaves[i].triangleCount;}}
        return best;
    }
};

} // namespace rtspatial3d
