// Single-threaded CGAL baseline for a full two-set spatial join.
//
//   cpu_join <setA> <setB>
//
// Each set is either a folder of per-object .off files or one multi-object
// .obj file (objects delimited by "o"/"g" lines, global vertex indices).
//
// Stages, each timed separately:
//   load  : parse files, build one CGAL Surface_mesh per object
//   build : one CGAL AABB_tree per object, both sides
//   query : per-object bbox filter (CGAL::box_intersection_d), then
//           AABB_tree::do_intersect(AABB_tree) on every candidate pair,
//           i.e. an exact triangle-triangle surface-intersection test
#include <CGAL/Simple_cartesian.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/AABB_tree.h>
#include <CGAL/AABB_traits.h>
#include <CGAL/AABB_face_graph_triangle_primitive.h>
#include <CGAL/box_intersection_d.h>
#include <CGAL/IO/polygon_soup_io.h>
#include <CGAL/Polygon_mesh_processing/orient_polygon_soup.h>
#include <CGAL/Polygon_mesh_processing/polygon_soup_to_polygon_mesh.h>
#include <CGAL/Polygon_mesh_processing/bbox.h>
#include <boost/filesystem.hpp>
#include <boost/geometry.hpp>
#include <boost/geometry/index/rtree.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <omp.h>

typedef CGAL::Simple_cartesian<double> Kernel;
typedef Kernel::Point_3 Point;
typedef CGAL::Surface_mesh<Point> Surface_mesh;
typedef CGAL::AABB_face_graph_triangle_primitive<Surface_mesh> Primitive;
typedef CGAL::AABB_traits<Kernel, Primitive> Traits;
typedef CGAL::AABB_tree<Traits> Tree;
typedef CGAL::Box_intersection_d::Box_with_info_d<double, 3, std::size_t> Box;
// Top level over set A's objects (the counterpart of our IAS): an R-tree of
// object boxes, maintained under insert/delete.
namespace bg = boost::geometry;
namespace bgi = boost::geometry::index;
typedef bg::model::point<double, 3, bg::cs::cartesian> RPoint;
typedef bg::model::box<RPoint> RBox;
typedef std::pair<RBox, std::size_t> RValue;
typedef bgi::rtree<RValue, bgi::rstar<16>> RTree;
static RBox toRBox(const CGAL::Bbox_3& b)
{
    return RBox(RPoint(b.xmin(), b.ymin(), b.zmin()), RPoint(b.xmax(), b.ymax(), b.zmax()));
}

namespace PMP = CGAL::Polygon_mesh_processing;
namespace fs = boost::filesystem;

typedef std::vector<std::vector<std::size_t>> Polygons;

static double since(std::chrono::high_resolution_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
}

// load breakdown: time in orient_polygon_soup and in soup -> mesh conversion
// (the rest of load is file I/O and parsing)
static double tOrient = 0, tToMesh = 0;

// Same soup -> mesh path as the per-query cpu_baseline (Mymesh::load_non_manifold_mesh).
static void soupToMesh(std::vector<Point>& points, Polygons& polygons, Surface_mesh& mesh)
{
    auto t0 = std::chrono::high_resolution_clock::now();
    PMP::orient_polygon_soup(points, polygons);
    tOrient += since(t0);
    t0 = std::chrono::high_resolution_clock::now();
    PMP::polygon_soup_to_polygon_mesh(points, polygons, mesh);
    tToMesh += since(t0);
}

static void loadOffFolder(const std::string& dir, std::vector<Surface_mesh>& meshes)
{
    std::vector<std::string> files;
    for (fs::directory_entry& e : fs::directory_iterator(dir))
        if (e.path().extension() == ".off") files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    meshes.reserve(files.size());
    for (const std::string& f : files) {
        std::vector<Point> points;
        Polygons polygons;
        if (!CGAL::IO::read_polygon_soup(f, points, polygons) || points.empty()) {
            std::cerr << "cannot read " << f << std::endl;
            std::exit(1);
        }
        meshes.emplace_back();
        soupToMesh(points, polygons, meshes.back());
    }
}

// OBJ face indices are global across the file, so each object's faces are
// remapped onto a compact local vertex list before building its mesh.
static void loadMultiObj(const std::string& path, std::vector<Surface_mesh>& meshes)
{
    std::FILE* fp = std::fopen(path.c_str(), "r");
    if (!fp) { std::cerr << "cannot open " << path << std::endl; std::exit(1); }

    std::vector<Point> globalVerts;
    Polygons faces;  // global, 0-based
    auto flush = [&]() {
        if (faces.empty()) return;
        std::unordered_map<std::size_t, std::size_t> remap;
        std::vector<Point> points;
        for (auto& f : faces)
            for (auto& v : f) {
                auto it = remap.find(v);
                if (it == remap.end()) {
                    it = remap.emplace(v, points.size()).first;
                    points.push_back(globalVerts.at(v));
                }
                v = it->second;
            }
        meshes.emplace_back();
        soupToMesh(points, faces, meshes.back());
        faces.clear();
    };

    char line[4096];
    while (std::fgets(line, sizeof(line), fp)) {
        if (line[0] == 'v' && line[1] == ' ') {
            double x, y, z;
            std::sscanf(line + 2, "%lf %lf %lf", &x, &y, &z);
            globalVerts.emplace_back(x, y, z);
        } else if ((line[0] == 'o' || line[0] == 'g') && line[1] == ' ') {
            flush();
        } else if (line[0] == 'f' && line[1] == ' ') {
            std::vector<std::size_t> f;
            char* p = line + 2;
            while (*p) {
                char* end;
                long idx = std::strtol(p, &end, 10);
                if (end == p) break;
                f.push_back(idx > 0 ? idx - 1 : globalVerts.size() + idx);
                p = end;
                while (*p && *p != ' ' && *p != '\t') ++p;  // skip "/vt/vn"
                while (*p == ' ' || *p == '\t') ++p;
            }
            faces.push_back(f);
        }
    }
    flush();
    std::fclose(fp);
}

static void loadSet(const std::string& path, std::vector<Surface_mesh>& meshes)
{
    if (fs::is_directory(path)) loadOffFolder(path, meshes);
    else loadMultiObj(path, meshes);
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

// Partitioning estimate (CPU_JOIN_CHUNK_SIZES="256,1024,..."): split each
// object's triangles into Morton-ordered chunks of C triangles and count
// how many triangles sit in a chunk whose bbox touches at least one
// triangle of the opposite set. A chunk that touches nothing cannot produce
// a hit, so its edges need not be traced; the retained fraction is the
// share of edge rays a chunk-level cull would still launch.
static void chunkOverlap(const std::vector<Surface_mesh>& self,
                         const std::vector<std::unique_ptr<Tree>>& other,
                         std::size_t chunk, const char* label)
{
    std::vector<CGAL::Bbox_3> otherBoxes;
    for (auto& t : other) otherBoxes.push_back(t->bbox());

    std::size_t total = 0, kept = 0, chunks = 0, keptChunks = 0;
    for (const Surface_mesh& m : self) {
        std::vector<CGAL::Bbox_3> triBoxes;
        triBoxes.reserve(m.number_of_faces());
        for (auto f : faces(m)) {
            CGAL::Bbox_3 b;
            for (auto v : vertices_around_face(m.halfedge(f), m)) b += m.point(v).bbox();
            triBoxes.push_back(b);
        }
        CGAL::Bbox_3 objBox;
        for (auto& b : triBoxes) objBox += b;

        std::vector<std::pair<std::uint64_t, std::size_t>> order(triBoxes.size());
        for (std::size_t i = 0; i < triBoxes.size(); ++i) {
            std::uint64_t code = 0;
            for (int d = 0; d < 3; ++d) {
                double lo = objBox.min(d), ext = objBox.max(d) - lo;
                double c = 0.5 * (triBoxes[i].min(d) + triBoxes[i].max(d));
                std::uint64_t q = ext > 0 ? (std::uint64_t)((c - lo) / ext * 2097151.0) : 0;
                code |= spreadBits21(q) << d;
            }
            order[i] = {code, i};
        }
        std::sort(order.begin(), order.end());

        for (std::size_t s = 0; s < order.size(); s += chunk) {
            std::size_t e = std::min(order.size(), s + chunk);
            CGAL::Bbox_3 cb;
            for (std::size_t k = s; k < e; ++k) cb += triBoxes[order[k].second];
            bool touches = false;
            for (std::size_t j = 0; j < other.size() && !touches; ++j)
                touches = CGAL::do_overlap(cb, otherBoxes[j]) && other[j]->do_intersect(cb);
            total += e - s;
            ++chunks;
            if (touches) { kept += e - s; ++keptChunks; }
        }
    }
    std::printf("chunk=%zu %s: %zu/%zu chunks kept, %zu/%zu triangles kept (%.2f%%)\n",
                chunk, label, keptChunks, chunks, kept, total, 100.0 * kept / total);
}

int main(int ac, char** av)
{
    if (ac < 3) {
        std::cout << "usage: cpu_join <setA: off-folder|multi.obj> <setB: off-folder|multi.obj>" << std::endl;
        return 1;
    }

    std::vector<Surface_mesh> A, B;
    auto t0 = std::chrono::high_resolution_clock::now();
    loadSet(av[1], A);
    loadSet(av[2], B);
    double tLoad = since(t0);
    std::printf("load breakdown: parse %.3f s, orient_polygon_soup %.3f s, soup to mesh %.3f s\n",
                tLoad - tOrient - tToMesh, tOrient, tToMesh);

    std::size_t triA = 0, triB = 0;
    for (auto& m : A) triA += m.number_of_faces();
    for (auto& m : B) triB += m.number_of_faces();
    std::cout << "set A: " << A.size() << " objects, " << triA << " triangles" << std::endl;
    std::cout << "set B: " << B.size() << " objects, " << triB << " triangles" << std::endl;

    // Build: one AABB tree per object. CGAL builds lazily on first query, so
    // force the hierarchy here to keep construction out of the query time.
    t0 = std::chrono::high_resolution_clock::now();
    // CPU_JOIN_PARALLEL=1: build the per-object trees and test the candidate
    // pairs with OpenMP (all cores); default is single-threaded (Table 3).
    const bool parallel = std::getenv("CPU_JOIN_PARALLEL") != nullptr;
    const int threads = parallel ? omp_get_max_threads() : 1;
    std::printf("threads: %d\n", threads);
    std::vector<std::unique_ptr<Tree>> treesA(A.size()), treesB(B.size());
    const long numTrees = (long)(A.size() + B.size());
    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (long i = 0; i < numTrees; ++i) {
        Surface_mesh& m = i < (long)A.size() ? A[i] : B[i - A.size()];
        std::unique_ptr<Tree>& t = i < (long)A.size() ? treesA[i] : treesB[i - A.size()];
        t.reset(new Tree(faces(m).first, faces(m).second, m));
        t->build();
    }
    // the top level over A, bulk-loaded (CPU_JOIN_SWEEP=1: none; every query
    // instead sweeps all object boxes, the filter of the earlier baseline)
    const bool sweep = std::getenv("CPU_JOIN_SWEEP") != nullptr;
    RTree rtreeA;
    if (!sweep) {
        std::vector<RValue> vals;
        vals.reserve(treesA.size());
        for (std::size_t i = 0; i < treesA.size(); ++i) vals.emplace_back(toRBox(treesA[i]->bbox()), i);
        rtreeA = RTree(vals.begin(), vals.end());  // packing (STR) bulk load
    }
    std::printf("top level: %s\n", sweep ? "none (box sweep per query)" : "R-tree over set-A objects");
    double tBuild = since(t0);

    if (const char* sizes = std::getenv("CPU_JOIN_CHUNK_SIZES")) {
        for (char* p = const_cast<char*>(sizes); *p;) {
            char* end;
            std::size_t c = std::strtoul(p, &end, 10);
            if (end == p) break;
            chunkOverlap(A, treesB, c, "A vs B");
            chunkOverlap(B, treesA, c, "B vs A");
            p = (*end == ',') ? end + 1 : end;
        }
    }

    // Query: object-level bbox filter, then exact tree-vs-tree test. Wrapped in
    // a lambda so the update experiment (CPU_JOIN_UPDATE) can query repeatedly;
    // a removed object has a null tree and is skipped.
    std::vector<std::pair<std::size_t, std::size_t>> candidates, pairs;
    std::vector<std::pair<double, bool>> perPair;  // (seconds, hit), filled only with CPU_JOIN_PAIR_TIMES
    const bool pairTimes = std::getenv("CPU_JOIN_PAIR_TIMES") != nullptr;
    double tFilter = 0;
    auto runQuery = [&]() -> double {
    auto tq0 = std::chrono::high_resolution_clock::now();
    candidates.clear();
    if (sweep) {
        std::vector<Box> boxesA, boxesB;
        boxesA.reserve(treesA.size());
        boxesB.reserve(B.size());
        for (std::size_t i = 0; i < treesA.size(); ++i) if (treesA[i]) boxesA.emplace_back(treesA[i]->bbox(), i);
        for (std::size_t j = 0; j < B.size(); ++j) boxesB.emplace_back(treesB[j]->bbox(), j);
        CGAL::box_intersection_d(boxesA.begin(), boxesA.end(), boxesB.begin(), boxesB.end(),
            [&](const Box& a, const Box& b) { candidates.emplace_back(a.info(), b.info()); });
    } else {
        // probe the R-tree with each B object's box (read-only, so in parallel)
        std::vector<std::vector<RValue>> hits(B.size());
        #pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
        for (long j = 0; j < (long)B.size(); ++j)
            rtreeA.query(bgi::intersects(toRBox(treesB[j]->bbox())), std::back_inserter(hits[j]));
        for (std::size_t j = 0; j < B.size(); ++j)
            for (const RValue& v : hits[j]) candidates.emplace_back(v.second, j);
    }
    tFilter = since(tq0);

    pairs.clear();
    perPair.clear();
    if (pairTimes) perPair.reserve(candidates.size());
    if (parallel && !pairTimes) {
        // candidate pairs are independent; dynamic scheduling because their
        // cost varies by orders of magnitude (e.g. 37 us to 590 us on MICrONS)
        std::vector<char> hit(candidates.size(), 0);
        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (long k = 0; k < (long)candidates.size(); ++k)
            hit[k] = treesA[candidates[k].first]->do_intersect(*treesB[candidates[k].second]);
        for (size_t k = 0; k < candidates.size(); ++k)
            if (hit[k]) pairs.push_back(candidates[k]);
    } else {
        for (auto& c : candidates) {
            std::chrono::high_resolution_clock::time_point tp;
            if (pairTimes) tp = std::chrono::high_resolution_clock::now();
            bool hit = treesA[c.first]->do_intersect(*treesB[c.second]);
            if (pairTimes) perPair.emplace_back(since(tp), hit);
            if (hit) pairs.push_back(c);
        }
    }

    return since(tq0);
    };
    double tQuery = runQuery();

    // CPU_JOIN_UPDATE=<object .off>: the update experiment of Table 3, mirroring
    // our --update-experiment. Set A is built without the object; it is then
    // inserted (build its AABB tree; parsing the file is not timed, as for our
    // system) and deleted again (free its tree), with a join after each step.
    if (const char* upd = std::getenv("CPU_JOIN_UPDATE")) {
        const std::size_t basePairs = pairs.size();
        std::vector<Surface_mesh> one;
        {
            std::vector<Point> points; Polygons polygons;
            if (!CGAL::IO::read_polygon_soup(upd, points, polygons) || points.empty()) {
                std::cerr << "cannot read " << upd << std::endl; return 1; }
            one.emplace_back(); soupToMesh(points, polygons, one.back());
        }
        const std::size_t updTris = one.back().number_of_faces();
        auto ti = std::chrono::high_resolution_clock::now();
        // the trees of A reference their meshes, so the new mesh stays in its own
        // container: pushing it into A could reallocate A and invalidate them
        Surface_mesh& m = one.back();
        treesA.emplace_back(new Tree(faces(m).first, faces(m).second, m));
        treesA.back()->build();
        if (!sweep) rtreeA.insert(RValue(toRBox(treesA.back()->bbox()), treesA.size() - 1));
        const double tInsert = since(ti);
        runQuery();
        const std::size_t insPairs = pairs.size();
        auto td = std::chrono::high_resolution_clock::now();
        if (!sweep) rtreeA.remove(RValue(toRBox(treesA.back()->bbox()), treesA.size() - 1));
        treesA.back().reset();
        treesA.pop_back();
        one.clear();
        const double tDelete = since(td);
        runQuery();
        std::printf("update: insert %.3f ms delete %.3f ms (%zu triangles); pairs base/after insert/after delete %zu/%zu/%zu\n",
                    tInsert * 1e3, tDelete * 1e3, updTris, basePairs, insPairs, pairs.size());
    }

    // CPU_JOIN_INSERT_DIR=<folder> CPU_JOIN_INSERT_K=<k>: batched insertion, mirroring
    // our --batch-insert-experiment. The first k objects of the folder (sorted) are
    // inserted at once: their AABB trees are built in parallel when CPU_JOIN_PARALLEL
    // is set (parsing not timed), followed by one join.
    if (const char* insDir = std::getenv("CPU_JOIN_INSERT_DIR")) {
        const std::size_t basePairs = pairs.size();
        std::vector<Surface_mesh> ins;   // own container, as above; not resized after the trees are built
        loadSet(insDir, ins);
        if (const char* k = std::getenv("CPU_JOIN_INSERT_K"))
            if ((std::size_t)std::atol(k) < ins.size()) ins.resize(std::atol(k));
        std::size_t insTris = 0;
        for (auto& m : ins) insTris += m.number_of_faces();
        auto ti = std::chrono::high_resolution_clock::now();
        const std::size_t first = treesA.size();
        treesA.resize(first + ins.size());
        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (long i = 0; i < (long)ins.size(); ++i) {
            treesA[first + i].reset(new Tree(faces(ins[i]).first, faces(ins[i]).second, ins[i]));
            treesA[first + i]->build();
        }
        if (!sweep)
            for (std::size_t i = first; i < treesA.size(); ++i) rtreeA.insert(RValue(toRBox(treesA[i]->bbox()), i));
        const double tInsert = since(ti);
        const double tQ = runQuery();
        std::printf("batch insert: %zu objects (%zu triangles) in %.3f ms on %d thread(s); join after %.3f ms; pairs base/after %zu/%zu\n",
                    ins.size(), insTris, tInsert * 1e3, threads, tQ * 1e3, basePairs, pairs.size());
    }

    if (pairTimes) {
        for (int h = 1; h >= 0; --h) {
            std::vector<double> ts;
            for (auto& p : perPair) if (p.second == (h == 1)) ts.push_back(p.first * 1e6);
            if (ts.empty()) continue;
            std::sort(ts.begin(), ts.end());
            double sum = 0;
            for (double t : ts) sum += t;
            std::printf("%s pairs: n=%zu total=%.3f ms mean=%.1f us median=%.1f us max=%.1f us\n",
                        h ? "intersecting" : "non-intersecting", ts.size(), sum / 1e3,
                        sum / ts.size(), ts[ts.size() / 2], ts.back());
        }
    }

    std::cout << "candidates (bbox overlap): " << candidates.size() << std::endl;
    std::cout << "intersecting pairs: " << pairs.size() << std::endl;
    std::printf("load: %.3f s\nbuild: %.3f ms\nquery: %.3f ms (bbox filter %.3f ms)\n",
                tLoad, tBuild * 1e3, tQuery * 1e3, tFilter * 1e3);

    if (ac >= 4) {
        std::sort(pairs.begin(), pairs.end());
        std::ofstream out(av[3]);
        for (auto& p : pairs) out << p.first << "," << p.second << "\n";
    }
    return 0;
}
