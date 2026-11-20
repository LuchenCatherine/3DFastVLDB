// SAH partitioning of large objects into units (see partition.h).

#include "partition/partition.h"
#include "renderer/SpatialJoinRenderer2.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <omp.h>

namespace rtspatial3d {

    long long partitionMinTrisFromEnv()
    {
        if (const char* e = std::getenv("RTSJ_PARTITION_MIN_TRIS")) return std::atoll(e);
        return 30000;
    }

    int pieceTrisFromEnv()
    {
        if (const char* e = std::getenv("RTSJ_PIECE_TRIS")) return std::max(1, std::atoi(e));
        return 1024;
    }

    bool batchPerObjectFromEnv()
    {
        const char* e = std::getenv("RTSJ_BATCH_PER_OBJECT");
        return !(e && std::atoi(e) == 0);
    }

    static AABB triangleBox(const TriangleMesh& m, const vec3i& t)
    {
        AABB b;
        for (int c = 0; c < 3; c++) {
            const vec3f& v = m.vertex[t[c]];
            b.minC[0] = std::min(b.minC[0], v.x); b.maxC[0] = std::max(b.maxC[0], v.x);
            b.minC[1] = std::min(b.minC[1], v.y); b.maxC[1] = std::max(b.maxC[1], v.y);
            b.minC[2] = std::min(b.minC[2], v.z); b.maxC[2] = std::max(b.maxC[2], v.z);
        }
        return b;
    }

    namespace {

        // Parallel equivalent of SpatialGrouper(pieceTris).bulkLoad(triBoxes,
        // all-ones): same bins, cost, tie order and degenerate fallback, so
        // the same pieces. Differences: ids are partitioned in place as [b,e)
        // ranges; large halves recurse as OpenMP tasks; each split takes 3
        // passes (bounds, binning, partition), run data-parallel over chunks
        // above kParallelCutoff so the top splits use every core. All
        // reductions are order-independent, so results are deterministic.
        struct ParallelSah {
            const std::vector<AABB>& boxes;
            const int cap;
            static constexpr int kBins = 16;
            static constexpr size_t kTaskCutoff = 32768;     // smaller ranges recurse serially
            static constexpr size_t kParallelCutoff = 262144; // larger ranges split data-parallel
            static constexpr size_t kChunk = 65536;           // elements per data-parallel chunk
            // Cap so per-chunk scratch fits on the stack: heap allocation in
            // these tasks is slow (worker arenas fragmented by file loading).
            static constexpr int kMaxChunks = 48;
            std::vector<float> center[3];
            std::vector<int> ids;
            std::vector<int> tmp;   // scratch for the data-parallel partition (disjoint [b,e) per range)
            std::vector<std::pair<size_t, size_t>> leaves;

            ParallelSah(const std::vector<AABB>& b, int c) : boxes(b), cap(c), ids(b.size())
            {
                // Reserve so leaves never reallocates inside the critical
                // section (same fragmented-arena malloc cost as above).
                leaves.reserve(2 * b.size() / std::max(1, c) + 16);
                if (b.size() > kParallelCutoff) tmp.resize(b.size());
                for (int a = 0; a < 3; a++) center[a].resize(b.size());
                for (size_t i = 0; i < b.size(); i++) {
                    ids[i] = (int)i;
                    for (int a = 0; a < 3; a++) center[a][i] = b[i].center(a);
                }
            }

            // identical to SpatialGrouper::bin()
            static int bin(float c, float lo, float span)
            {
                if (!(span > 0)) return 0;
                int k = (int)(((double)c - lo) / span * kBins);
                return std::max(0, std::min(kBins - 1, k));
            }

            struct Bins {
                float lo[3], hi[3];
                AABB box[3][kBins];
                long long count[3][kBins];
            };

            // pass 1: centroid bounds of all 3 axes over ids[b,e)
            void bounds(size_t b, size_t e, float* lo, float* hi) const
            {
                for (int a = 0; a < 3; a++) { lo[a] = std::numeric_limits<float>::max(); hi[a] = -lo[a]; }
                for (size_t i = b; i < e; i++) {
                    const int id = ids[i];
                    for (int a = 0; a < 3; a++) {
                        const float c = center[a][id];
                        lo[a] = std::min(lo[a], c); hi[a] = std::max(hi[a], c);
                    }
                }
            }

            // pass 2: bin ids[b,e) along all 3 axes (axes with span <= 0 skipped)
            void binRange(size_t b, size_t e, const float* lo, const float* span, Bins& out) const
            {
                for (int a = 0; a < 3; a++)
                    for (int k = 0; k < kBins; k++) { out.box[a][k] = AABB{}; out.count[a][k] = 0; }
                for (size_t i = b; i < e; i++) {
                    const int id = ids[i];
                    for (int a = 0; a < 3; a++) {
                        if (!(span[a] > 0)) continue;
                        const int k = bin(center[a][id], lo[a], span[a]);
                        out.box[a][k].expand(boxes[id]);
                        out.count[a][k]++;
                    }
                }
            }

            // Recursively splits ids[b,e) until <= cap; records leaf ranges.
            void run(size_t b, size_t e)
            {
                const size_t n = e - b;
                if (n <= (size_t)cap) {
                    #pragma omp critical(parallel_sah_leaves)
                    leaves.emplace_back(b, e);
                    return;
                }
                const bool dataParallel = n > kParallelCutoff;
                const int chunks = dataParallel ? (int)std::min<size_t>(kMaxChunks, (n + kChunk - 1) / kChunk) : 1;
                auto chunkBegin = [&](int c) { return b + n * (size_t)c / chunks; };

                // ---- pass 1: bounds ----
                float lo[3], hi[3], span[3];
                if (!dataParallel) {
                    bounds(b, e, lo, hi);
                } else {
                    float clo[3 * kMaxChunks], chi[3 * kMaxChunks];
                    #pragma omp taskloop grainsize(1) default(shared)
                    for (int c = 0; c < chunks; c++) bounds(chunkBegin(c), chunkBegin(c + 1), &clo[3 * c], &chi[3 * c]);
                    for (int a = 0; a < 3; a++) { lo[a] = std::numeric_limits<float>::max(); hi[a] = -lo[a]; }
                    for (int c = 0; c < chunks; c++)
                        for (int a = 0; a < 3; a++) { lo[a] = std::min(lo[a], clo[3 * c + a]); hi[a] = std::max(hi[a], chi[3 * c + a]); }
                }
                for (int a = 0; a < 3; a++) span[a] = hi[a] - lo[a];

                // ---- pass 2: binning ----
                Bins bins;
                if (!dataParallel) {
                    binRange(b, e, lo, span, bins);
                } else {
                    Bins cb[kMaxChunks];
                    #pragma omp taskloop grainsize(1) default(shared)
                    for (int c = 0; c < chunks; c++) binRange(chunkBegin(c), chunkBegin(c + 1), lo, span, cb[c]);
                    for (int a = 0; a < 3; a++)
                        for (int k = 0; k < kBins; k++) {
                            bins.box[a][k] = AABB{}; bins.count[a][k] = 0;
                            for (int c = 0; c < chunks; c++) { bins.box[a][k].expand(cb[c].box[a][k]); bins.count[a][k] += cb[c].count[a][k]; }
                        }
                }

                // ---- SAH split choice (SpatialGrouper::bestSplit order: axis 0..2, boundary ascending, strict <) ----
                int bestAxis = -1, bestBoundary = -1;
                double bestCost = std::numeric_limits<double>::infinity();
                for (int a = 0; a < 3; a++) {
                    if (!(span[a] > 0)) continue;
                    AABB lb[kBins], rb[kBins];
                    long long ln[kBins], rn[kBins];
                    AABB box; long long cnt = 0;
                    for (int k = 0; k < kBins; k++) { box.expand(bins.box[a][k]); cnt += bins.count[a][k]; lb[k] = box; ln[k] = cnt; }
                    box = AABB{}; cnt = 0;
                    for (int k = kBins - 1; k >= 0; k--) { box.expand(bins.box[a][k]); cnt += bins.count[a][k]; rb[k] = box; rn[k] = cnt; }
                    for (int k = 0; k < kBins - 1; k++) {
                        if (!ln[k] || !rn[k + 1]) continue;
                        const double cost = lb[k].surfaceArea() * ln[k] + rb[k + 1].surfaceArea() * rn[k + 1];
                        if (cost < bestCost) { bestCost = cost; bestAxis = a; bestBoundary = k; }
                    }
                }

                // ---- pass 3: partition (SpatialGrouper::divide) ----
                size_t mid = b;
                if (bestAxis >= 0) {
                    const std::vector<float>& c = center[bestAxis];
                    const float blo = lo[bestAxis], bspan = span[bestAxis];
                    auto goesLeft = [&](int id) { return bin(c[id], blo, bspan) <= bestBoundary; };
                    if (!dataParallel) {
                        mid = std::partition(ids.begin() + b, ids.begin() + e, goesLeft) - ids.begin();
                    } else {
                        // count per chunk, prefix-sum, scatter into tmp[b,e), copy back
                        size_t nLeft[kMaxChunks + 1] = {0};
                        #pragma omp taskloop grainsize(1) default(shared)
                        for (int k = 0; k < chunks; k++) {
                            size_t cnt = 0;
                            for (size_t i = chunkBegin(k); i < chunkBegin(k + 1); i++) cnt += goesLeft(ids[i]);
                            nLeft[k + 1] = cnt;
                        }
                        for (int k = 0; k < chunks; k++) nLeft[k + 1] += nLeft[k];
                        mid = b + nLeft[chunks];
                        #pragma omp taskloop grainsize(1) default(shared)
                        for (int k = 0; k < chunks; k++) {
                            size_t l = b + nLeft[k], r = mid + (chunkBegin(k) - b - nLeft[k]);
                            for (size_t i = chunkBegin(k); i < chunkBegin(k + 1); i++) {
                                const int id = ids[i];
                                if (goesLeft(id)) tmp[l++] = id; else tmp[r++] = id;
                            }
                        }
                        #pragma omp taskloop grainsize(1) default(shared)
                        for (int k = 0; k < chunks; k++)
                            std::copy(tmp.begin() + chunkBegin(k), tmp.begin() + chunkBegin(k + 1), ids.begin() + chunkBegin(k));
                    }
                }
                if (mid == b || mid == e) {
                    // Degenerate (all centers coincide): match SpatialGrouper's
                    // fallback, which with unit weights alternates ascending ids.
                    std::sort(ids.begin() + b, ids.begin() + e);
                    std::vector<int> t(ids.begin() + b, ids.begin() + e);
                    size_t w = b;
                    for (size_t i = 0; i < n; i += 2) ids[w++] = t[i];
                    mid = w;
                    for (size_t i = 1; i < n; i += 2) ids[w++] = t[i];
                }

                if (n > kTaskCutoff) {
                    #pragma omp task default(shared) firstprivate(b, mid)
                    run(b, mid);
                    run(mid, e);
                    #pragma omp taskwait
                } else {
                    run(b, mid);
                    run(mid, e);
                }
            }

            // Pieces as id lists, in the same left-to-right order SpatialGrouper emits.
            std::vector<std::vector<int>> pieces()
            {
                if (omp_in_parallel()) {
                    run(0, ids.size()); // tasks join the caller's team (partitionLargeObjects)
                } else {
                    #pragma omp parallel
                    #pragma omp single
                    run(0, ids.size());
                }
                std::sort(leaves.begin(), leaves.end());
                std::vector<std::vector<int>> out;
                out.reserve(leaves.size());
                for (const auto& r : leaves) out.emplace_back(ids.begin() + r.first, ids.begin() + r.second);
                return out;
            }
        };

    } // namespace

    std::vector<std::vector<int>> sahPartitionParallel(const std::vector<AABB>& triBoxes, int pieceTris)
    {
        ParallelSah sah(triBoxes, pieceTris);
        return sah.pieces();
    }

    std::vector<Unit> partitionObject(const TriangleMesh& m, int objectId,
                                         long long minTris, int pieceTris,
                                         std::vector<vec3i>& pieceOrderedIndex)
    {
        const size_t T = m.index.size();
        std::vector<Unit> units;
        pieceOrderedIndex.clear();

        if (minTris <= 0 || (long long)T < minTris) {
            AABB box;
            for (const vec3f& v : m.vertex) {
                box.minC[0] = std::min(box.minC[0], v.x); box.maxC[0] = std::max(box.maxC[0], v.x);
                box.minC[1] = std::min(box.minC[1], v.y); box.maxC[1] = std::max(box.maxC[1], v.y);
                box.minC[2] = std::min(box.minC[2], v.z); box.maxC[2] = std::max(box.maxC[2], v.z);
            }
            units.push_back({objectId, 0, T, box});
            return units;
        }

        std::vector<AABB> triBoxes(T);
        for (size_t t = 0; t < T; t++) triBoxes[t] = triangleBox(m, m.index[t]);

        const std::vector<std::vector<int>> pieces = sahPartitionParallel(triBoxes, pieceTris);

        pieceOrderedIndex.reserve(T);
        for (const auto& piece : pieces) {
            const size_t begin = pieceOrderedIndex.size();
            AABB box;
            for (int t : piece) { pieceOrderedIndex.push_back(m.index[t]); box.expand(triBoxes[t]); }
            units.push_back({objectId, begin, pieceOrderedIndex.size() - begin, box});
        }
        return units;
    }

    PartitionResult partitionLargeObjects(const std::vector<TriangleMesh>& models,
                                          long long minTris, int pieceTris)
    {
        auto t0 = std::chrono::high_resolution_clock::now();
        const int N = (int)models.size();
        PartitionResult r;
        r.pieceOrderedIndex.resize(N);

        // Per-object units in parallel, then concatenated in object order.
        std::vector<std::vector<Unit>> perObject(N);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < N; i++)
            perObject[i] = partitionObject(models[i], i, minTris, pieceTris, r.pieceOrderedIndex[i]);

        size_t total = 0;
        for (const auto& u : perObject) total += u.size();
        r.units.reserve(total);
        for (auto& u : perObject) r.units.insert(r.units.end(), u.begin(), u.end());
        for (int i = 0; i < N; i++) if (!r.pieceOrderedIndex[i].empty()) r.numPartitioned++;
        r.seconds = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        return r;
    }

} // namespace rtspatial3d
