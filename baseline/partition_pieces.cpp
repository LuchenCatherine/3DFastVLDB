// Prototype: partition large objects into spatially compact pieces for the
// GPU engine, and cull pieces that cannot take part in any intersection.
//
//   partition_pieces <setA_dir> <setB_dir> <piece_tris> <outA_dir> <outB_dir> [box|exact|nocull] [morton|sah]
//
// Each object's triangles are cut into pieces of at most <piece_tris>
// triangles, either by Morton order of centroids ("morton", default) or by
// the engine's own SpatialGrouper (FixedCapacity binned-SAH split over
// per-triangle boxes, "sah"); piece k of object "name" is written as
// "<name>__p<k>.off". Unless "nocull" is given, a piece is kept only if its
// bbox overlaps at least one piece bbox of the opposite set: if triangles
// ta and tb intersect, their pieces' boxes overlap, so the cull never drops
// a piece that holds part of an intersection (exact, not approximate).
//
// "exact" adds a second stage on top of the box stage: for every
// overlapping piece pair (a, b), a is kept only if some triangle of b
// intersects a's bbox (and symmetrically for b). If ta and tb intersect,
// tb intersects box(a), so this cull is still conservative.
#include "SpatialGrouper.h"
#include <CGAL/Simple_cartesian.h>
#include <CGAL/box_intersection_d.h>
#include <atomic>
#include <boost/filesystem.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = boost::filesystem;
typedef CGAL::Box_intersection_d::Box_with_info_d<double, 3, std::size_t> Box;
typedef CGAL::Simple_cartesian<double> Kernel;

struct Piece {
    std::string name;
    std::vector<std::array<float, 3>> verts;
    std::vector<std::array<int, 3>> tris;
    double lo[3], hi[3];
    bool keep = false;
    CGAL::Bbox_3 bbox() const { return CGAL::Bbox_3(lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]); }
};

// Does any triangle of `src` intersect `box`? Counts triangle tests done.
static bool anyTriangleInBox(const Piece& src, const CGAL::Bbox_3& box, std::size_t& tests)
{
    for (auto& t : src.tris) {
        ++tests;
        auto P = [&](int c) { auto& v = src.verts[t[c]]; return Kernel::Point_3(v[0], v[1], v[2]); };
        if (CGAL::do_intersect(Kernel::Triangle_3(P(0), P(1), P(2)), box)) return true;
    }
    return false;
}

static std::uint64_t spreadBits21(std::uint64_t x)
{
    x &= 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffffULL;
    x = (x | x << 16) & 0x1f0000ff0000ffULL;
    x = (x | x << 8)  & 0x100f00f00f00f00fULL;
    x = (x | x << 4)  & 0x10c30c30c30c30c3ULL;
    x = (x | x << 2)  & 0x1249249249249249ULL;
    return x;
}

static std::vector<char> slurp(const std::string& path)
{
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    std::fseek(fp, 0, SEEK_END);
    long n = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::vector<char> buf(n + 1);
    if (std::fread(buf.data(), 1, n, fp) != (size_t)n) { std::fprintf(stderr, "short read %s\n", path.c_str()); std::exit(1); }
    buf[n] = 0;
    std::fclose(fp);
    return buf;
}

// Triangle-only OFF (the MICrONS / HuBMAP exports), parsed with strtof/strtol.
static void readOff(const std::string& path, std::vector<std::array<float, 3>>& V, std::vector<std::array<int, 3>>& F)
{
    std::vector<char> buf = slurp(path);
    char* p = buf.data();
    while (*p && *p != '\n') ++p;  // "OFF"
    long nv = std::strtol(p, &p, 10), nf = std::strtol(p, &p, 10);
    std::strtol(p, &p, 10);
    V.resize(nv);
    F.resize(nf);
    for (long i = 0; i < nv; ++i)
        for (int d = 0; d < 3; ++d) V[i][d] = std::strtof(p, &p);
    for (long i = 0; i < nf; ++i) {
        long k = std::strtol(p, &p, 10);
        if (k != 3) { std::fprintf(stderr, "%s: non-triangle face\n", path.c_str()); std::exit(1); }
        for (int d = 0; d < 3; ++d) F[i][d] = (int)std::strtol(p, &p, 10);
    }
}

static void partitionSet(const std::string& dir, std::size_t pieceTris, bool sah, std::vector<Piece>& pieces, std::size_t& inTris)
{
    std::vector<std::string> files;
    for (fs::directory_entry& e : fs::directory_iterator(dir))
        if (e.path().extension() == ".off") files.push_back(e.path().string());
    std::sort(files.begin(), files.end());

    for (const std::string& f : files) {
        std::vector<std::array<float, 3>> V;
        std::vector<std::array<int, 3>> F;
        readOff(f, V, F);
        inTris += F.size();
        std::string stem = fs::path(f).stem().string();

        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        for (auto& v : V)
            for (int d = 0; d < 3; ++d) { lo[d] = std::min(lo[d], (double)v[d]); hi[d] = std::max(hi[d], (double)v[d]); }

        // Each piece is a list of triangle ids into F.
        std::vector<std::vector<std::size_t>> groups;
        if (sah) {
            std::vector<rtspatial3d::AABB> boxes(F.size());
            for (std::size_t i = 0; i < F.size(); ++i)
                for (int c = 0; c < 3; ++c)
                    for (int d = 0; d < 3; ++d) {
                        boxes[i].minC[d] = std::min(boxes[i].minC[d], V[F[i][c]][d]);
                        boxes[i].maxC[d] = std::max(boxes[i].maxC[d], V[F[i][c]][d]);
                    }
            rtspatial3d::SpatialGrouper g((int)pieceTris);
            g.bulkLoad(boxes, std::vector<long long>(F.size(), 1));
            for (auto& lf : g.leaves) groups.emplace_back(lf.objectIndices.begin(), lf.objectIndices.end());
        } else {
            std::vector<std::pair<std::uint64_t, std::size_t>> order(F.size());
            for (std::size_t i = 0; i < F.size(); ++i) {
                std::uint64_t code = 0;
                for (int d = 0; d < 3; ++d) {
                    double c = (V[F[i][0]][d] + V[F[i][1]][d] + V[F[i][2]][d]) / 3.0;
                    double ext = hi[d] - lo[d];
                    std::uint64_t q = ext > 0 ? (std::uint64_t)((c - lo[d]) / ext * 2097151.0) : 0;
                    code |= spreadBits21(q) << d;
                }
                order[i] = {code, i};
            }
            std::sort(order.begin(), order.end());
            for (std::size_t s = 0; s < order.size(); s += pieceTris) {
                groups.emplace_back();
                for (std::size_t t = s; t < std::min(order.size(), s + pieceTris); ++t) groups.back().push_back(order[t].second);
            }
        }

        for (std::size_t k = 0; k < groups.size(); ++k) {
            Piece pc;
            pc.name = stem + "__p" + std::to_string(k);
            for (int d = 0; d < 3; ++d) { pc.lo[d] = 1e300; pc.hi[d] = -1e300; }
            std::unordered_map<int, int> remap;
            for (std::size_t tid : groups[k]) {
                std::array<int, 3> tri;
                for (int c = 0; c < 3; ++c) {
                    int g = F[tid][c];
                    auto it = remap.find(g);
                    if (it == remap.end()) {
                        it = remap.emplace(g, (int)pc.verts.size()).first;
                        pc.verts.push_back(V[g]);
                        for (int d = 0; d < 3; ++d) {
                            pc.lo[d] = std::min(pc.lo[d], (double)V[g][d]);
                            pc.hi[d] = std::max(pc.hi[d], (double)V[g][d]);
                        }
                    }
                    tri[c] = it->second;
                }
                pc.tris.push_back(tri);
            }
            pieces.push_back(std::move(pc));
        }
    }
}

static void writeSet(const std::vector<Piece>& pieces, const std::string& dir, std::size_t& keptTris, std::size_t& keptPieces)
{
    fs::create_directories(dir);
    for (const Piece& pc : pieces) {
        if (!pc.keep) continue;
        ++keptPieces;
        keptTris += pc.tris.size();
        std::FILE* fp = std::fopen((dir + "/" + pc.name + ".off").c_str(), "w");
        std::fprintf(fp, "OFF\n%zu %zu 0\n", pc.verts.size(), pc.tris.size());
        for (auto& v : pc.verts) std::fprintf(fp, "%.9g %.9g %.9g\n", v[0], v[1], v[2]);
        for (auto& t : pc.tris) std::fprintf(fp, "3 %d %d %d\n", t[0], t[1], t[2]);
        std::fclose(fp);
    }
}

int main(int ac, char** av)
{
    if (ac < 6) {
        std::printf("usage: partition_pieces <setA_dir> <setB_dir> <piece_tris> <outA_dir> <outB_dir> [box|exact|nocull] [morton|sah]\n");
        return 1;
    }
    const std::size_t pieceTris = std::strtoul(av[3], nullptr, 10);
    const std::string mode = ac > 6 ? av[6] : "box";
    const bool cull = mode != "nocull";

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<Piece> A, B;
    std::size_t inA = 0, inB = 0;
    const bool sah = ac > 7 && std::string(av[7]) == "sah";
    partitionSet(av[1], pieceTris, sah, A, inA);
    partitionSet(av[2], pieceTris, sah, B, inB);
    double tPart = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();

    t0 = std::chrono::high_resolution_clock::now();
    if (cull) {
        std::vector<Box> boxesA, boxesB;
        boxesA.reserve(A.size());
        boxesB.reserve(B.size());
        for (std::size_t i = 0; i < A.size(); ++i) boxesA.emplace_back(A[i].bbox(), i);
        for (std::size_t j = 0; j < B.size(); ++j) boxesB.emplace_back(B[j].bbox(), j);
        std::vector<std::pair<std::size_t, std::size_t>> cand;
        CGAL::box_intersection_d(boxesA.begin(), boxesA.end(), boxesB.begin(), boxesB.end(),
            [&](const Box& a, const Box& b) { cand.emplace_back(a.info(), b.info()); });
        double tBox = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        std::printf("stage 1 (piece box vs piece box): %zu candidate piece pairs, %.3f ms\n", cand.size(), tBox * 1e3);

        if (mode == "exact") {
            // keep flags are only ever set to true, so racing writes are benign
            std::vector<std::atomic<char>> kA(A.size()), kB(B.size());
            for (auto& k : kA) k = 0;
            for (auto& k : kB) k = 0;
            std::atomic<std::size_t> tests{0}, pairsHit{0};
            #pragma omp parallel for schedule(dynamic, 4096)
            for (long c = 0; c < (long)cand.size(); ++c) {
                std::size_t a = cand[c].first, b = cand[c].second, n = 0;
                bool hitA = !kA[a] && anyTriangleInBox(B[b], A[a].bbox(), n);
                bool hitB = !kB[b] && anyTriangleInBox(A[a], B[b].bbox(), n);
                if (hitA) kA[a] = 1;
                if (hitB) kB[b] = 1;
                if (hitA || hitB) ++pairsHit;
                tests += n;
            }
            for (std::size_t i = 0; i < A.size(); ++i) A[i].keep = kA[i];
            for (std::size_t j = 0; j < B.size(); ++j) B[j].keep = kB[j];
            std::printf("stage 2 (piece box vs opposite triangles): %zu triangle-box tests (%.1f per candidate pair), %zu pairs with a hit\n",
                        tests.load(), (double)tests.load() / cand.size(), pairsHit.load());
        } else {
            for (auto& c : cand) { A[c.first].keep = true; B[c.second].keep = true; }
        }
    } else {
        for (auto& p : A) p.keep = true;
        for (auto& p : B) p.keep = true;
    }
    double tCull = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();

    std::size_t keptTrisA = 0, keptTrisB = 0, keptA = 0, keptB = 0;
    writeSet(A, av[4], keptTrisA, keptA);
    writeSet(B, av[5], keptTrisB, keptB);

    std::printf("piece_tris=%zu mode=%s split=%s\n", pieceTris, mode.c_str(), sah ? "sah" : "morton");
    std::printf("set A: %zu/%zu pieces kept, %zu/%zu triangles (%.2f%%)\n", keptA, A.size(), keptTrisA, inA, 100.0 * keptTrisA / inA);
    std::printf("set B: %zu/%zu pieces kept, %zu/%zu triangles (%.2f%%)\n", keptB, B.size(), keptTrisB, inB, 100.0 * keptTrisB / inB);
    std::printf("partition: %.3f s, cull total (CPU): %.3f ms\n", tPart, tCull * 1e3);
    return 0;
}
