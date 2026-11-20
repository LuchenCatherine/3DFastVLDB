// Shared-vertex contact detection (see touch.h).

#include "touch/touch.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <omp.h>

namespace rtspatial3d {

    namespace {

        inline uint32_t bitsOf(float f)
        {
            if (f == 0.0f) f = 0.0f; // -0 and +0 are the same position
            uint32_t u;
            std::memcpy(&u, &f, sizeof(u));
            return u;
        }

        // Mixes the position bits; top kBucketBits select the bucket.
        inline int bucketOf(uint32_t x, uint32_t y, uint32_t z)
        {
            uint64_t h = (uint64_t)x * 0x9E3779B97F4A7C15ULL;
            h ^= ((uint64_t)y + 0x632BE59BD9B4E019ULL) * 0xC2B2AE3D27D4EB4FULL;
            h ^= ((uint64_t)z + 0x165667B19E3779F9ULL) * 0x94D049BB133111EBULL;
            h ^= h >> 31;
            return (int)(h >> (64 - VertexIndex::kBucketBits));
        }

        using Entry = VertexIndex::Entry;

        inline bool samePos(const Entry& a, const Entry& b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
        inline bool lessPos(const Entry& a, const Entry& b)
        {
            if (a.x != b.x) return a.x < b.x;
            if (a.y != b.y) return a.y < b.y;
            if (a.z != b.z) return a.z < b.z;
            return a.obj < b.obj;
        }

        inline Entry entryOf(const vec3f& p, int obj) { return Entry{bitsOf(p.x), bitsOf(p.y), bitsOf(p.z), obj}; }

        // Sort by (position, object); drop a position repeated within one object.
        void sortUnique(std::vector<Entry>& v)
        {
            std::sort(v.begin(), v.end(), lessPos);
            v.erase(std::unique(v.begin(), v.end(), [](const Entry& a, const Entry& b) { return samePos(a, b) && a.obj == b.obj; }),
                    v.end());
        }

        // Merge-join two sorted buckets: calls emit(objA, objB) for every
        // pair of entries at the same position.
        template <typename F>
        void joinBucket(const std::vector<Entry>& a, const std::vector<Entry>& b, F emit)
        {
            size_t i = 0, j = 0;
            while (i < a.size() && j < b.size()) {
                const Entry& ea = a[i];
                const Entry& eb = b[j];
                if (!samePos(ea, eb)) {
                    // compare positions only (obj is the last key)
                    Entry pa = ea, pb = eb;
                    pa.obj = pb.obj = 0;
                    if (lessPos(pa, pb)) i++; else j++;
                    continue;
                }
                size_t i2 = i, j2 = j;
                while (i2 < a.size() && samePos(a[i2], ea)) i2++;
                while (j2 < b.size() && samePos(b[j2], ea)) j2++;
                for (size_t p = i; p < i2; p++)
                    for (size_t q = j; q < j2; q++) emit(a[p].obj, b[q].obj);
                i = i2; j = j2;
            }
        }

        // visit vertices [b, e) of the flat numbering across objects, with their object id
        template <typename F>
        void forRange(const std::vector<std::pair<const vec3f*, size_t>>& objects, const std::vector<size_t>& objStart,
                      size_t b, size_t e, F f)
        {
            size_t o = std::upper_bound(objStart.begin(), objStart.end(), b) - objStart.begin() - 1;
            for (size_t k = b; k < e; k++) {
                while (k >= objStart[o + 1]) o++;
                f(objects[o].first[k - objStart[o]], (int)o);
            }
        }

    } // namespace

    size_t VertexIndex::size() const
    {
        size_t s = 0;
        for (const auto& b : bucket) s += b.size();
        return s;
    }

    void VertexIndex::build(const std::vector<std::pair<const vec3f*, size_t>>& objects)
    {
        bucket.assign(kBuckets, {});
        // flat vertex numbering across objects, split into equal chunks
        std::vector<size_t> objStart(objects.size() + 1, 0);
        for (size_t i = 0; i < objects.size(); i++) objStart[i + 1] = objStart[i] + objects[i].second;
        const size_t N = objStart.back();
        if (N == 0) return;
        const int chunks = std::max(1, std::min(4 * omp_get_max_threads(), (int)(N / 65536) + 1));
        auto chunkBegin = [&](int c) { return N * (size_t)c / chunks; };
        // 1. per (chunk, bucket) counts; 2. sized buckets; 3. scatter
        std::vector<size_t> count((size_t)chunks * kBuckets, 0);
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < chunks; c++) {
            size_t* cnt = &count[(size_t)c * kBuckets];
            forRange(objects, objStart, chunkBegin(c), chunkBegin(c + 1), [&](const vec3f& p, int) {
                const Entry e = entryOf(p, 0);
                cnt[bucketOf(e.x, e.y, e.z)]++;
            });
        }
        std::vector<size_t> offset((size_t)chunks * kBuckets);
        for (int b = 0; b < kBuckets; b++) {
            size_t run = 0;
            for (int c = 0; c < chunks; c++) { offset[(size_t)c * kBuckets + b] = run; run += count[(size_t)c * kBuckets + b]; }
            bucket[b].resize(run);
        }
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < chunks; c++) {
            size_t* off = &offset[(size_t)c * kBuckets];
            forRange(objects, objStart, chunkBegin(c), chunkBegin(c + 1), [&](const vec3f& p, int o) {
                const Entry e = entryOf(p, o);
                const int b = bucketOf(e.x, e.y, e.z);
                bucket[b][off[b]++] = e;
            });
        }
        // 4. per bucket: sort by position, drop per-object duplicates
        #pragma omp parallel for schedule(dynamic, 16)
        for (int b = 0; b < kBuckets; b++) sortUnique(bucket[b]);
    }

    void VertexIndex::add(int obj, const vec3f* v, size_t n)
    {
        if (bucket.empty()) bucket.assign(kBuckets, {});
        std::vector<std::vector<Entry>> mine(kBuckets);
        for (size_t i = 0; i < n; i++) {
            const Entry e = entryOf(v[i], obj);
            mine[bucketOf(e.x, e.y, e.z)].push_back(e);
        }
        #pragma omp parallel for schedule(dynamic, 16)
        for (int b = 0; b < kBuckets; b++) {
            if (mine[b].empty()) continue;
            sortUnique(mine[b]);
            const size_t mid = bucket[b].size();
            bucket[b].insert(bucket[b].end(), mine[b].begin(), mine[b].end());
            std::inplace_merge(bucket[b].begin(), bucket[b].begin() + mid, bucket[b].end(), lessPos);
        }
    }

    std::vector<std::pair<int, int>> sharedVertexPairs(const VertexIndex& A, const VertexIndex& B, bool selfJoin)
    {
        std::vector<std::pair<int, int>> pairs;
        if (A.bucket.empty() || B.bucket.empty()) return pairs;
        std::vector<std::vector<std::pair<int, int>>> perBucket(VertexIndex::kBuckets);
        #pragma omp parallel for schedule(dynamic, 16)
        for (int b = 0; b < VertexIndex::kBuckets; b++) {
            auto& out = perBucket[b];
            joinBucket(A.bucket[b], B.bucket[b], [&](int a, int o) {
                if (!(selfJoin && a == o)) out.emplace_back(a, o);
            });
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
        }
        for (auto& v : perBucket) pairs.insert(pairs.end(), v.begin(), v.end());
        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        return pairs;
    }

    std::vector<int> sharedVertexObjects(const vec3f* v, size_t n, const VertexIndex& other)
    {
        std::vector<int> objs;
        if (other.bucket.empty()) return objs;
        std::vector<std::vector<Entry>> mine(VertexIndex::kBuckets);
        for (size_t i = 0; i < n; i++) {
            const Entry e = entryOf(v[i], -1);
            mine[bucketOf(e.x, e.y, e.z)].push_back(e);
        }
        std::vector<std::vector<int>> perBucket(VertexIndex::kBuckets);
        #pragma omp parallel for schedule(dynamic, 16)
        for (int b = 0; b < VertexIndex::kBuckets; b++) {
            if (mine[b].empty()) continue;
            sortUnique(mine[b]);
            joinBucket(mine[b], other.bucket[b], [&](int, int o) { perBucket[b].push_back(o); });
        }
        for (auto& p : perBucket) objs.insert(objs.end(), p.begin(), p.end());
        std::sort(objs.begin(), objs.end());
        objs.erase(std::unique(objs.begin(), objs.end()), objs.end());
        return objs;
    }

    bool touchEnabledFromEnv()
    {
        const char* e = std::getenv("RTSJ_TOUCH");
        return e && std::atoi(e) != 0;
    }

} // namespace rtspatial3d
