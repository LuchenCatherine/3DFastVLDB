// Update cost without position bias: insert a folder of objects into set A one
// at a time, then delete randomly chosen original objects of set A one at a
// time, and write the surviving objects' paths so that a separate process can
// join a from-scratch build over them (the renderer frees no device memory on
// delete, so a second build in this process could exhaust it on MICrONS).
//
// Why: an object inserted last sits at the end of the merged buffers, so
// deleting it right away moves no data (the best case). Deleting random
// original objects measures deletion at random buffer positions. No warm-up
// insertion is used: the first insertion after a build grows the ray buffers
// once, which is visible in the per-insert times and does not move a median
// over several insertions.
//
// Each timed step prints one "#update-random: INSERT <i> <seconds>" or
// "#update-random: DELETE <id> <seconds>" line, followed by a summary with
// medians.

#include "experiments/experiments.h"

namespace rtspatial3d {

  int runUpdateRandomExperiment(int ac, char **av)
  {
    if (ac < 7) {
      std::cout << "Usage: " << av[0]
                 << " --update-random-experiment <setA_folder> <setB_folder> <launchDim> <insert_folder> <numDeletes> [<seed>=1]"
                 << std::endl;
      return 0;
    }
    const std::string setA_path = av[2], setB_path = av[3], insPath = av[5];
    const int launchDim = std::atoi(av[4]);
    const int numDeletes = std::atoi(av[6]);
    const unsigned seed = (ac > 7) ? (unsigned)std::atoi(av[7]) : 1u;

    auto listFolder = [](const std::string& dir) {
        std::vector<std::string> paths;
        for (fs::directory_entry& e : fs::directory_iterator(dir)) paths.push_back(e.path().string());
        std::sort(paths.begin(), paths.end());
        return paths;
    };
    auto loadPaths = [](const std::vector<std::string>& paths, std::vector<TriangleMesh>& models, std::vector<std::string>& names) {
        models.resize(paths.size());
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < (int)paths.size(); i++) models[i].addTriangleMesh(paths[i]);
        for (const std::string& p : paths) names.push_back(fs::path(p).stem().string());
    };
    std::vector<TriangleMesh> setA_models, setB_models, insModels;
    std::vector<std::string> setA_names, setB_names, insNames;
    const std::vector<std::string> setA_paths = listFolder(setA_path), insPaths = listFolder(insPath);
    loadPaths(setA_paths, setA_models, setA_names);
    loadPaths(listFolder(setB_path), setB_models, setB_names);
    loadPaths(insPaths, insModels, insNames); // parsed up front, outside the timing
    const int nA = (int)setA_models.size();
    if (numDeletes > nA) { std::cout << "numDeletes exceeds the objects of set A" << std::endl; return 1; }

    // Objects to delete: a seeded random sample of the original objects of set A.
    std::vector<int> deleteIds(nA);
    for (int i = 0; i < nA; i++) deleteIds[i] = i;
    std::mt19937 rng(seed);
    std::shuffle(deleteIds.begin(), deleteIds.end(), rng);
    deleteIds.resize(numDeletes);

    std::cout << "#update-random: set A " << nA << " objects, set B " << setB_models.size() << " objects, inserting "
               << insModels.size() << ", then deleting " << numDeletes << " random originals (seed " << seed << ")" << std::endl;

    SpatialJoinRenderer *sjrenderer = new SpatialJoinRenderer();
    sjrenderer->names(Set::A) = setA_names;
    sjrenderer->names(Set::A).insert(sjrenderer->names(Set::A).end(), insNames.begin(), insNames.end());
    sjrenderer->names(Set::B) = setB_names;
    sjrenderer->render(setA_models, launchDim);
    std::cout << "#update-random: ---- base join ----" << std::endl;
    sjrenderer->query(setB_models, false, false, "");

    auto median = [](std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };

    std::vector<double> insTimes, delTimes;
    int nextId = nA;
    for (size_t i = 0; i < insModels.size(); i++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        sjrenderer->appendObject(Set::A, insModels[i], nextId++);
        sjrenderer->addObject(Set::A, insModels[i]);
        const double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        insTimes.push_back(dt);
        std::cout << "#update-random: INSERT " << i << " " << dt << std::endl;
    }
    for (int id : deleteIds) {
        auto t0 = std::chrono::high_resolution_clock::now();
        sjrenderer->removeObject(Set::A, id);
        const double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        delTimes.push_back(dt);
        std::cout << "#update-random: DELETE " << id << " " << dt << std::endl;
    }
    std::cout << "#update-random: SUMMARY inserts=" << insTimes.size() << " median_insert_ms=" << median(insTimes) * 1e3
               << " deletes=" << delTimes.size() << " median_delete_ms=" << median(delTimes) * 1e3 << std::endl;

    // Correctness: the maintained index must give the pairs of a fresh build
    // over the survivors (originals not deleted, plus all inserted objects).
    // Their paths go to update_random_survivors.txt for a separate join.
    std::cout << "#update-random: ---- join over the maintained index ----" << std::endl;
    sjrenderer->queryResident("update_random_live_pairs.csv");
    std::vector<char> deleted(nA, 0);
    for (int id : deleteIds) deleted[id] = 1;
    std::ofstream surv("update_random_survivors.txt");
    for (int i = 0; i < nA; i++) if (!deleted[i]) surv << setA_paths[i] << "\n";
    for (const std::string& p : insPaths) surv << p << "\n";
    return 0;
  }

} // namespace rtspatial3d
