// Raygen mode: one launch casting both ray directions vs. two launches
// with one direction each, on the same built structures.

#include "experiments/experiments.h"

namespace rtspatial3d {

  int runRaygenModeExperiment(int ac, char **av)
  {
    if (ac < 6) {
      std::cout << "Usage: " << av[0]
                 << " --raygen-mode-experiment <setA_folder> <setB_folder_or_file> <launchDim> <face_threshold> [<reps>]"
                 << std::endl;
      return 0;
    }
    std::string setA_path = std::string(av[2]);
    std::string setB_path = std::string(av[3]);
    const int launchDim = std::atoi(av[4]);
    const int face_threshold = std::atoi(av[5]);
    const int reps = (ac > 6) ? std::atoi(av[6]) : 5;
    const bool isSelfJoin = (setA_path == setB_path);

    SpatialJoinRenderer *sjrenderer = new SpatialJoinRenderer();

    std::vector<std::string> setA_paths;
    for (fs::directory_entry& AS : fs::directory_iterator(setA_path))
        setA_paths.push_back(AS.path().string());
    std::sort(setA_paths.begin(), setA_paths.end());

    std::vector<TriangleMesh> setA_models;
    for (const std::string& file_path : setA_paths) {
        TriangleMesh model1;
        model1.addTriangleMesh(file_path);
        if (model1.index.size() < face_threshold) continue;
        setA_models.push_back(model1);
    }
    std::cout << "#raygen-mode-experiment: base set A has " << setA_models.size() << " objects" << std::endl;
    std::vector<TriangleMesh> setB_models = loadQuerySet(setB_path, face_threshold);
    std::cout << "#raygen-mode-experiment: set B has " << setB_models.size() << " objects" << std::endl;
    sjrenderer->render(setA_models, launchDim);

    // A normal query sets up set B and the launch parameters launchOnce() reuses.
    sjrenderer->query(setB_models, isSelfJoin, false);

    std::vector<double> combinedTimes, splitTimes;
    for (int r = 0; r < reps; r++) {
        double tCombined = sjrenderer->launchOnce(0);
        combinedTimes.push_back(tCombined);

        double tSplit1 = sjrenderer->launchOnce(1);
        double tSplit2 = sjrenderer->launchOnce(2);
        splitTimes.push_back(tSplit1 + tSplit2);

        std::cout << "#raygen-mode-experiment: rep " << r
                  << " combined=" << tCombined
                  << "s  split=" << (tSplit1 + tSplit2)
                  << "s (dir1=" << tSplit1 << "s, dir2=" << tSplit2 << "s)" << std::endl;
    }

    double sumCombined = 0, sumSplit = 0;
    for (double t : combinedTimes) sumCombined += t;
    for (double t : splitTimes) sumSplit += t;
    std::cout << "#raygen-mode-experiment: mean combined=" << (sumCombined / reps)
              << "s, mean split=" << (sumSplit / reps)
              << "s, ratio (split/combined)=" << (sumSplit / sumCombined) << std::endl;

    return 0;
  }

} // namespace rtspatial3d
