// Insert stream: insert objects one at a time, querying set B every
// <queryEvery> inserts; final pairs go to stream_final_pairs.csv.

#include "experiments/experiments.h"

namespace rtspatial3d {

  int runInsertStreamExperiment(int ac, char **av)
  {
    if (ac < 6) {
      std::cout << "Usage: " << av[0]
                 << " --insert-stream-experiment <setA_folder> <setB_folder> <launchDim> <insert_folder> [<queryEvery>=1]" << std::endl;
      return 0;
    }
    const std::string setA_path = av[2], setB_path = av[3], insPath = av[5];
    const int launchDim = std::atoi(av[4]);
    const int queryEvery = (ac > 6) ? std::max(1, std::atoi(av[6])) : 1;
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
    loadPaths(listFolder(setA_path), setA_models, setA_names);
    loadPaths(listFolder(setB_path), setB_models, setB_names);
    std::vector<std::string> insPaths = listFolder(insPath);
    if (const char* e = std::getenv("RTSJ_STREAM_SHUFFLE")) {
        std::mt19937 rng((unsigned)std::atoi(e));
        std::shuffle(insPaths.begin(), insPaths.end(), rng);
    }
    loadPaths(insPaths, insModels, insNames); // parsed up front, outside the insert timing
    std::cout << "#stream: set A " << setA_models.size() << " objects, set B " << setB_models.size()
               << " objects, inserting " << insModels.size() << ", query every " << queryEvery << std::endl;

    SpatialJoinRenderer *sjrenderer = new SpatialJoinRenderer();
    sjrenderer->names(Set::A) = setA_names;
    sjrenderer->names(Set::A).insert(sjrenderer->names(Set::A).end(), insNames.begin(), insNames.end());
    sjrenderer->names(Set::B) = setB_names;
    sjrenderer->render(setA_models, launchDim);
    sjrenderer->query(setB_models, false, false, "");

    double insertSeconds = 0, querySeconds = 0;
    int queries = 0;
    int nextId = (int)setA_models.size();
    for (size_t i = 0; i < insModels.size(); i++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        sjrenderer->appendObject(Set::A, insModels[i], nextId++);
        sjrenderer->addObject(Set::A, insModels[i]);
        auto t1 = std::chrono::high_resolution_clock::now();
        const double dt = std::chrono::duration<double>(t1 - t0).count();
        insertSeconds += dt;
        std::cout << "#stream: insert " << i << " took " << dt << " s" << std::endl;
        const bool last = i + 1 == insModels.size();
        if ((i + 1) % queryEvery == 0 || last) {
            auto q0 = std::chrono::high_resolution_clock::now();
            sjrenderer->query(setB_models, false, true, last ? "stream_final_pairs.csv" : "");
            const double dq = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - q0).count();
            querySeconds += dq;
            queries++;
            std::cout << "#stream: query after insert " << i << " took " << dq << " s" << std::endl;
        }
    }
    std::cout << "#stream: SUMMARY inserts=" << insModels.size() << " insert_total=" << insertSeconds
               << " s (mean " << insertSeconds / std::max<size_t>(1, insModels.size()) * 1e3 << " ms), queries=" << queries
               << " query_total=" << querySeconds << " s (mean " << querySeconds / std::max(1, queries) * 1e3 << " ms)" << std::endl;
    return 0;
  }

} // namespace rtspatial3d
