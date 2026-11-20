// Removal: remove objects one at a time (forward or reverse id order).
// At checkpoints, self-join the live index and a fresh build over the
// survivors; the pair counts should match. Zero survivors are not checked.

#include "experiments/experiments.h"

namespace rtspatial3d {

  int runRemovalExperiment(int ac, char **av)
  {
    if (ac < 5) {
      std::cout << "Usage: " << av[0]
                 << " --removal-experiment <setA_folder> <launchDim> <face_threshold> [<checkpointEvery>] [<maxRemovals>] [<reverse:0|1>]"
                 << std::endl;
      return 0;
    }
    std::string setA_path = std::string(av[2]);
    const int launchDim = std::atoi(av[3]);
    const int face_threshold = std::atoi(av[4]);
    const int checkpointEvery = (ac > 5) ? std::atoi(av[5]) : 1;
    // Stop after this many removals (-1 = all); removing all N is O(N^2).
    const int maxRemovals = (ac > 6) ? std::atoi(av[6]) : -1;
    // Forward always removes the front of the merged buffer (worst case:
    // the whole tail shifts); reverse always removes the end (no shift).
    const bool reverse = (ac > 7) && std::atoi(av[7]) != 0;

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
    std::cout << "#removal: loaded " << N << " objects, will remove all of them one at a time" << std::endl;

    SpatialJoinRenderer *sjrenderer = new SpatialJoinRenderer();
    sjrenderer->render(allModels, launchDim);

    const int removalLimit = (maxRemovals >= 0) ? std::min(maxRemovals, N) : N;
    int mismatches = 0, checksRun = 0;
    for (int k = 0; k < removalLimit; k++) {
        const int idToRemove = reverse ? (N - 1 - k) : k;
        auto t0 = std::chrono::high_resolution_clock::now();
        sjrenderer->removeObject(Set::A, idToRemove);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::cout << "#removal: removed object " << idToRemove << " (" << (k + 1) << "/" << N << " removed"
                   << (reverse ? ", reverse order" : ", forward order")
                   << ") (TOTAL incl. above breakdown line = " << std::chrono::duration<double>(t1 - t0).count()
                   << "s), " << (N - 1 - k) << " objects remain" << std::endl;

        const int remaining = N - 1 - k;
        const bool isCheckpoint = remaining > 0 &&
            (((k + 1) % checkpointEvery == 0) || (k == N - 1) || (k == 0));
        if (!isCheckpoint) continue;

        // Survivors: suffix [k+1, N) when forward, prefix [0, N-1-k) when reverse.
        std::vector<TriangleMesh> survivors = reverse
            ? std::vector<TriangleMesh>(allModels.begin(), allModels.begin() + (N - 1 - k))
            : std::vector<TriangleMesh>(allModels.begin() + (k + 1), allModels.end());
        std::cout << "#removal: checkpoint at " << remaining << " remaining -- self-joining live renderer..." << std::endl;
        sjrenderer->query(survivors, true, false, "");
        SpatialJoinRenderer *freshRenderer = new SpatialJoinRenderer();
        freshRenderer->render(survivors, launchDim);
        std::cout << "#removal: checkpoint -- self-joining FRESH from-scratch renderer over the same "
                   << remaining << " survivors..." << std::endl;
        freshRenderer->query(survivors, true, false, "");
        delete freshRenderer;
        checksRun++;
    }

    std::cout << "#removal: DONE. Removed " << removalLimit << "/" << N << " objects one at a time, " << checksRun
               << " checkpoint(s) run (compare each pair of consecutive '#spatial join: found N intersecting pairs'"
               << " lines above by hand -- live vs. fresh should match exactly at every checkpoint)." << std::endl;
    return 0;
  }

} // namespace rtspatial3d
