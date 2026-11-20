// Batch removal: remove ids 0..K-1 with one batched call vs. K single
// calls, then self-join both and a fresh build over the survivors.

#include "experiments/experiments.h"

namespace rtspatial3d {

  int runBatchRemovalExperiment(int ac, char **av)
  {
    if (ac < 6) {
      std::cout << "Usage: " << av[0]
                 << " --batch-removal-experiment <setA_folder> <launchDim> <face_threshold> <K>"
                 << std::endl;
      return 0;
    }
    std::string setA_path = std::string(av[2]);
    const int launchDim = std::atoi(av[3]);
    const int face_threshold = std::atoi(av[4]);
    const int K = std::atoi(av[5]);

    std::vector<std::string> setA_paths;
    for (fs::directory_entry& AS : fs::directory_iterator(setA_path))
        setA_paths.push_back(AS.path().string());
    std::sort(setA_paths.begin(), setA_paths.end());

    std::vector<TriangleMesh> allModels;
    for (const std::string& file_path : setA_paths) {
        TriangleMesh model1;
        model1.addTriangleMesh(file_path);
        if (model1.index.size() < face_threshold) continue;
        allModels.push_back(model1);
    }
    const int N = (int)allModels.size();
    std::cout << "#batch-removal: loaded " << N << " objects, removing the first " << K
               << " via one batch call vs. " << K << " sequential single calls" << std::endl;

    std::vector<int> idsToRemove(K);
    std::iota(idsToRemove.begin(), idsToRemove.end(), 0);

    SpatialJoinRenderer *batchRenderer = new SpatialJoinRenderer();
    batchRenderer->render(allModels, launchDim);
    auto tBatchStart = std::chrono::high_resolution_clock::now();
    batchRenderer->removeObjects(Set::A, idsToRemove);
    auto tBatchEnd = std::chrono::high_resolution_clock::now();
    std::cout << "#batch-removal: BATCH path wall-clock (excl. above breakdown line) = "
               << std::chrono::duration<double>(tBatchEnd - tBatchStart).count() << "s" << std::endl;

    SpatialJoinRenderer *loopRenderer = new SpatialJoinRenderer();
    loopRenderer->render(allModels, launchDim);
    auto tLoopStart = std::chrono::high_resolution_clock::now();
    for (int id : idsToRemove) loopRenderer->removeObject(Set::A, id);
    auto tLoopEnd = std::chrono::high_resolution_clock::now();
    std::cout << "#batch-removal: LOOP path wall-clock (K sequential single-object calls) = "
               << std::chrono::duration<double>(tLoopEnd - tLoopStart).count() << "s" << std::endl;

    std::vector<TriangleMesh> survivors(allModels.begin() + K, allModels.end());
    std::cout << "#batch-removal: self-joining BATCH renderer's live state..." << std::endl;
    batchRenderer->query(survivors, true, false, "");
    std::cout << "#batch-removal: self-joining LOOP renderer's live state..." << std::endl;
    loopRenderer->query(survivors, true, false, "");
    SpatialJoinRenderer *freshRenderer = new SpatialJoinRenderer();
    freshRenderer->render(survivors, launchDim);
    std::cout << "#batch-removal: self-joining FRESH from-scratch renderer over the same "
               << survivors.size() << " survivors..." << std::endl;
    freshRenderer->query(survivors, true, false, "");

    std::cout << "#batch-removal: DONE (compare the three '#spatial join: found N intersecting pairs' lines"
               << " above by hand -- BATCH, LOOP, and FRESH should all match exactly)." << std::endl;
    return 0;
  }

} // namespace rtspatial3d
