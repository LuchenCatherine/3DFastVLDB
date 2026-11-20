// Unique-edge extraction, serial and parallel (see edge_dedup.h).

#include "edge_dedup/edge_dedup.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <omp.h>
#include <unordered_set>

namespace rtspatial3d {

    namespace {

        inline uint64_t edgeKey(int a, int b)
        {
            const uint32_t lo = (uint32_t)std::min(a, b), hi = (uint32_t)std::max(a, b);
            return ((uint64_t)lo << 32) | hi;
        }

        inline int corner(const vec3i& t, int k) { return k == 0 ? t.x : (k == 1 ? t.y : t.z); }

        // edge slot p = 3t + k is (corner k, corner k+1) of triangle t
        inline vec2i slotEdge(const vec3i* tris, size_t p, int off)
        {
            const vec3i& t = tris[p / 3];
            const int k = (int)(p % 3);
            return vec2i(corner(t, k) + off, corner(t, (k + 1) % 3) + off);
        }

        // Edge-slot boundaries of the segments: [3*segStart[s], 3*segStart[s+1]).
        std::vector<size_t> slotBounds(size_t T, const std::vector<size_t>* segStart)
        {
            std::vector<size_t> bounds;
            if (segStart && !segStart->empty()) for (size_t s : *segStart) bounds.push_back(3 * s);
            else bounds.push_back(0);
            bounds.push_back(3 * T);
            return bounds;
        }

        // First-occurrence dedup with one hash set.
        void serialUniqueEdges(const vec3i* tris, size_t T, int off, std::vector<vec2i>& out,
                               const std::vector<size_t>* segStart, std::vector<size_t>* segEdges)
        {
            const std::vector<size_t> bounds = slotBounds(T, segStart);
            std::unordered_set<uint64_t> seen;
            seen.reserve(T * 3 / 2 + 4);
            out.clear();
            out.reserve(T * 3 / 2 + 4);
            if (segEdges) segEdges->assign(bounds.size() - 1, 0);
            for (size_t s = 0; s + 1 < bounds.size(); s++) {
                const size_t before = out.size();
                for (size_t p = bounds[s]; p < bounds[s + 1]; p++) {
                    const vec2i e = slotEdge(tris, p, 0);
                    if (seen.insert(edgeKey(e.x, e.y)).second) out.emplace_back(e.x + off, e.y + off);
                }
                if (segEdges) (*segEdges)[s] = out.size() - before;
            }
        }

        // Same output as serialUniqueEdges, via bucketed scatter (edge_dedup.h).
        void parallelUniqueEdges(const vec3i* tris, size_t T, int off, std::vector<vec2i>& out,
                                 const std::vector<size_t>* segStart, std::vector<size_t>* segEdges)
        {
            const size_t E = 3 * T;
            const int threads = omp_get_max_threads();
            const int kBuckets = 256;
            const int chunks = std::max(1, std::min(4 * threads, (int)(E / 65536) + 1));
            auto chunkBegin = [&](int c) { return E * (size_t)c / chunks; };
            auto bucketOf = [](uint64_t key) { return (int)((key * 0x9E3779B97F4A7C15ULL) >> 56); }; // top 8 bits

            // 1. per (chunk, bucket) counts -> offsets; scatter (key, p) bucket-major, p ascending within a bucket
            std::vector<size_t> count((size_t)chunks * kBuckets, 0);
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < chunks; c++) {
                size_t* cnt = &count[(size_t)c * kBuckets];
                for (size_t p = chunkBegin(c); p < chunkBegin(c + 1); p++) {
                    const vec2i e = slotEdge(tris, p, 0);
                    cnt[bucketOf(edgeKey(e.x, e.y))]++;
                }
            }
            std::vector<size_t> offset((size_t)chunks * kBuckets), bucketBegin(kBuckets + 1, 0);
            size_t run = 0;
            for (int b = 0; b < kBuckets; b++) {
                bucketBegin[b] = run;
                for (int c = 0; c < chunks; c++) { offset[(size_t)c * kBuckets + b] = run; run += count[(size_t)c * kBuckets + b]; }
            }
            bucketBegin[kBuckets] = run;
            struct Entry { uint64_t key; uint32_t p; };
            std::vector<Entry> entries(E);
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < chunks; c++) {
                size_t* off2 = &offset[(size_t)c * kBuckets];
                for (size_t p = chunkBegin(c); p < chunkBegin(c + 1); p++) {
                    const vec2i e = slotEdge(tris, p, 0);
                    const uint64_t key = edgeKey(e.x, e.y);
                    entries[off2[bucketOf(key)]++] = Entry{key, (uint32_t)p};
                }
            }

            // 2. per bucket: keep the smallest p of every key (entries are in p order)
            std::vector<uint8_t> keep(E, 0);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int b = 0; b < kBuckets; b++) {
                const size_t n = bucketBegin[b + 1] - bucketBegin[b];
                std::unordered_set<uint64_t> seen;
                seen.reserve(n / 2 + 4);
                for (size_t i = bucketBegin[b]; i < bucketBegin[b + 1]; i++)
                    if (seen.insert(entries[i].key).second) keep[entries[i].p] = 1;
            }
            std::vector<Entry>().swap(entries);

            // 3. compact kept slots in p order, segment by segment (segments
            //    are split into chunks for balance); count kept per segment
            const std::vector<size_t> bounds = slotBounds(T, segStart);
            const size_t S = bounds.size() - 1;
            std::vector<size_t> pieceB;          // compaction pieces: sub-ranges of segments
            std::vector<size_t> pieceSeg;
            const size_t kPiece = std::max<size_t>(65536, E / (16 * (size_t)threads) + 1);
            for (size_t s = 0; s < S; s++)
                for (size_t p = bounds[s]; p < bounds[s + 1]; p += kPiece) { pieceB.push_back(p); pieceSeg.push_back(s); }
            const size_t P = pieceB.size();
            auto pieceEnd = [&](size_t i) { return std::min(pieceB[i] + kPiece, bounds[pieceSeg[i] + 1]); };
            std::vector<size_t> kept(P + 1, 0);
            #pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)P; i++) {
                size_t cnt = 0;
                for (size_t p = pieceB[i]; p < pieceEnd(i); p++) cnt += keep[p];
                kept[i + 1] = cnt;
            }
            if (segEdges) {
                segEdges->assign(S, 0);
                for (size_t i = 0; i < P; i++) (*segEdges)[pieceSeg[i]] += kept[i + 1];
            }
            for (size_t i = 0; i < P; i++) kept[i + 1] += kept[i];
            out.resize(kept[P]);
            #pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)P; i++) {
                size_t w = kept[i];
                for (size_t p = pieceB[i]; p < pieceEnd(i); p++)
                    if (keep[p]) out[w++] = slotEdge(tris, p, off);
            }
        }

    } // namespace

    bool edgeDedupEnabledFromEnv()
    {
        static const bool enabled = [] { const char* e = std::getenv("RTSJ_EDGE_DEDUP"); return !(e && std::atoi(e) == 0); }();
        return enabled;
    }

    void uniqueEdges(const vec3i* tris, size_t T, int vertexOffset, std::vector<vec2i>& out,
                     const std::vector<size_t>* segStart, std::vector<size_t>* segEdges)
    {
        if (!edgeDedupEnabledFromEnv()) {
            // every edge slot, in slot order; each segment keeps 3 slots per triangle
            out.resize(3 * T);
            #pragma omp parallel for schedule(static) if (T >= kParallelDedupMinTris && !omp_in_parallel())
            for (long p = 0; p < (long)(3 * T); p++) out[p] = slotEdge(tris, (size_t)p, vertexOffset);
            if (segEdges) {
                const std::vector<size_t> bounds = slotBounds(T, segStart);
                segEdges->assign(bounds.size() - 1, 0);
                for (size_t s = 0; s + 1 < bounds.size(); s++) (*segEdges)[s] = bounds[s + 1] - bounds[s];
            }
            return;
        }
        if (T >= kParallelDedupMinTris && !omp_in_parallel())
            parallelUniqueEdges(tris, T, vertexOffset, out, segStart, segEdges);
        else
            serialUniqueEdges(tris, T, vertexOffset, out, segStart, segEdges);
    }

} // namespace rtspatial3d
