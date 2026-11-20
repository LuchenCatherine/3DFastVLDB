// Default mode: positional join of set A against set B (see the usage
// overview in main2.cpp).

#include "experiments/experiments.h"

namespace rtspatial3d {

  int runJoin(int ac, char **av)
  {
    if (ac < 2) {

      std::cout << "Please provide the folder for set A (background models)!" << std::endl;
      return 0;
    }
    else if (ac < 3) {
      std::cout << "Please provide set B: a single query model file, or a folder for a full set-B join!" << std::endl;
      return 0;
    }
    else if (ac < 4) {
      std::cout << "Please provide the launch dimension!" << std::endl;
      return 0;
    }
    else if (ac < 5) {
      std::cout << "Please provide the face threshold!" << std::endl;
      return 0;
    }

    // Default mode: positional join (see the usage overview at the top).
    std::string setA_path = std::string(av[1]);
    std::string setB_path = std::string(av[2]);
    const int launchDim = std::atoi(av[3]);
    const int face_threshold = std::atoi(av[4]);
    const bool isSelfJoin = (setA_path == setB_path);
    // Repeat the same query against the one built set-A index (warmup runs untimed).
    const int numRuns = (ac > 5) ? std::atoi(av[5]) : 1;
    const int warmupRuns = (ac > 6) ? std::atoi(av[6]) : 0;

    auto t1 = std::chrono::high_resolution_clock::now();
    SpatialJoinRenderer *sjrenderer = new SpatialJoinRenderer();
    auto t2 = std::chrono::high_resolution_clock::now();

    std::ofstream outFile("RToutput.txt"); 

    std::chrono::duration<double> duration;

    duration = t2 - t1;
    std::cout << "spatial join renderer set up: " << duration.count() << " seconds" << std::endl; 
    outFile << "spatial join renderer set up: " << duration.count() << " seconds" << std::endl; 
    

    auto tLoadAStart = std::chrono::high_resolution_clock::now();
    std::vector<std::string> setA_paths;
    for (fs::directory_entry& AS : fs::directory_iterator(setA_path))
        setA_paths.push_back(AS.path().string());
    std::sort(setA_paths.begin(), setA_paths.end());

    // Parse files in parallel into a pre-sized buffer, then filter serially
    // to keep the sorted order.
    std::vector<TriangleMesh> setA_models_raw(setA_paths.size());
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < (int)setA_paths.size(); i++) {
        setA_models_raw[i].addTriangleMesh(setA_paths[i]);
    }
    std::vector<TriangleMesh> setA_models;
    std::vector<std::string> setA_names;
    setA_models.reserve(setA_paths.size());
    setA_names.reserve(setA_paths.size());
    for (size_t i = 0; i < setA_paths.size(); i++)
    {
        if (setA_models_raw[i].index.size() < (size_t)face_threshold) continue;

        setA_names.push_back(fs::path(setA_paths[i]).stem().string());
        setA_models.push_back(std::move(setA_models_raw[i]));
    }
    auto tLoadAEnd = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> loadADuration = tLoadAEnd - tLoadAStart;

    std::cout << "#spatial join: " << setA_models.size() << " set-A models" << std::endl;
    std::cout << "#spatial join: loading: file I/O + OFF parsing (set A) took " << loadADuration.count() << " seconds" << std::endl;

    auto tLoadBStart = std::chrono::high_resolution_clock::now();
    std::vector<TriangleMesh> setB_models;
    std::vector<std::string> setB_names;
    if (fs::is_directory(setB_path)) {
      std::vector<std::string> setB_paths;
      for (fs::directory_entry& AS : fs::directory_iterator(setB_path))
          setB_paths.push_back(AS.path().string());
      std::sort(setB_paths.begin(), setB_paths.end());

      std::vector<TriangleMesh> setB_models_raw(setB_paths.size());
      #pragma omp parallel for schedule(dynamic)
      for (int i = 0; i < (int)setB_paths.size(); i++) {
          setB_models_raw[i].addTriangleMesh(setB_paths[i]);
      }
      setB_models.reserve(setB_paths.size());
      setB_names.reserve(setB_paths.size());
      for (size_t i = 0; i < setB_paths.size(); i++)
      {
          if (setB_models_raw[i].index.size() < (size_t)face_threshold) continue;

          setB_names.push_back(fs::path(setB_paths[i]).stem().string());
          setB_models.push_back(std::move(setB_models_raw[i]));
      }
    } else {
      TriangleMesh query_model;
      query_model.addTriangleMesh(setB_path);
      setB_models.push_back(query_model);
      setB_names.push_back(fs::path(setB_path).stem().string());
    }
    auto tLoadBEnd = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> loadBDuration = tLoadBEnd - tLoadBStart;

    std::cout << "#spatial join: " << setB_models.size() << " set-B models"
               << (isSelfJoin ? " (self join: set A == set B)" : "") << std::endl;
    std::cout << "#spatial join: loading: file I/O + OFF parsing (set B) took " << loadBDuration.count() << " seconds" << std::endl;

    sjrenderer->render(setA_models, launchDim);
    sjrenderer->names(Set::A) = setA_names;
    sjrenderer->names(Set::B) = setB_names;

    // Each query() is one full join of the two indexes; set B is the second
    // dataset, not a one-sided query (see the naming note at query() in
    // SpatialJoinRenderer2.h). Set A was built once above; run 0 builds set B
    // and later runs reuse both, so measured runs time the warm join only.
    for (int run = 0; run < warmupRuns + numRuns; run++) {
      std::cout << "#spatial join: ---- run " << run
                 << (run < warmupRuns ? " (warmup)" : " (measured)") << " ----" << std::endl;
      // Runs after the first reuse set B's structures (steady-state query cost).
      const bool reuseQueryCache = (run > 0) && !isSelfJoin;
      // Dump pairs by name on the last run only.
      const std::string dumpPath = (run == warmupRuns + numRuns - 1) ? "our_pairs.csv" : "";
      sjrenderer->query(setB_models, isSelfJoin, reuseQueryCache, dumpPath);
    }

    // Extra paths are distinct query sets, each joined once: warm process,
    // but data not seen before.
    for (int i = 7; i < ac; i++) {
      std::string extraPath = std::string(av[i]);
      auto tLoadStart = std::chrono::high_resolution_clock::now();
      std::vector<TriangleMesh> extraModels = loadQuerySet(extraPath, face_threshold);
      auto tLoadEnd = std::chrono::high_resolution_clock::now();
      std::chrono::duration<double> loadDuration = tLoadEnd - tLoadStart;
      std::cout << "#spatial join: ---- distinct query " << (i - 7)
                 << " (\"" << extraPath << "\", " << extraModels.size()
                 << " models, first touch, environment already warm) ----" << std::endl;
      std::cout << "#spatial join: file I/O + OFF parsing took " << loadDuration.count() << " seconds" << std::endl;
      sjrenderer->query(extraModels, false, false);
    }

    outFile.close();
    return 0;
  }

} // namespace rtspatial3d
