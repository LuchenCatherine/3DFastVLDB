// Batch insert: insert the first K objects of <insert_folder> with one
// batched call vs. K single calls, then self-join both and a fresh build.

#include "experiments/experiments.h"

namespace rtspatial3d {

  int runBatchInsertExperiment(int ac, char **av)
  {
    if (ac < 7) {
      std::cout << "Usage: " << av[0]
                 << " --batch-insert-experiment <setA_base_folder> <insert_folder> <launchDim> <face_threshold> <K>"
                 << std::endl;
      return 0;
    }
    const std::string basePath = std::string(av[2]), insPath = std::string(av[3]);
    const int launchDim = std::atoi(av[4]);
    const int face_threshold = std::atoi(av[5]);
    const int K = std::atoi(av[6]);
    auto loadFolder = [&](const std::string& dir) {
        std::vector<std::string> paths;
        for (fs::directory_entry& e : fs::directory_iterator(dir)) paths.push_back(e.path().string());
        std::sort(paths.begin(), paths.end());
        std::vector<TriangleMesh> ms;
        for (const std::string& fp : paths) {
            TriangleMesh m; m.addTriangleMesh(fp);
            if ((int)m.index.size() < face_threshold) continue;
            ms.push_back(m);
        }
        return ms;
    };
    std::vector<TriangleMesh> base = loadFolder(basePath);
    std::vector<TriangleMesh> ins = loadFolder(insPath);
    if ((int)ins.size() > K) ins.resize(K);
    std::cout << "#batch-insert: base " << base.size() << " objects, inserting the first " << ins.size()
               << " of " << insPath << " via one batch call vs. " << ins.size() << " sequential single calls" << std::endl;

    // RTSJ_UPDATE_WARMUP=<obj.off>: insert this object into both indexes first,
    // untimed. A build allocates the ray buffers to fit, so the first insert after
    // it pays a one-time buffer growth; later growths happen only every 25% of new
    // data (factor 1.25). Without it, both paths pay that growth once inside the
    // timed region (the batch path in its single append, the loop path in its
    // first insert), so the comparison stays fair either way.
    std::vector<TriangleMesh> warm;
    if (const char* w = std::getenv("RTSJ_UPDATE_WARMUP")) { warm.emplace_back(); warm.back().addTriangleMesh(w); }
    auto warmUp = [&](SpatialJoinRenderer* r) {
        for (size_t i = 0; i < warm.size(); i++) {
            r->appendObject(Set::A, warm[i], (int)(base.size() + i));
            r->addObject(Set::A, warm[i]);
        }
    };
    const int firstId = (int)(base.size() + warm.size());

    SpatialJoinRenderer *batchRenderer = new SpatialJoinRenderer();
    batchRenderer->render(base, launchDim);
    warmUp(batchRenderer);
    auto tBatchStart = std::chrono::high_resolution_clock::now();
    batchRenderer->addObjects(Set::A, ins, firstId);
    auto tBatchEnd = std::chrono::high_resolution_clock::now();
    std::cout << "#batch-insert: BATCH path wall-clock = "
               << std::chrono::duration<double>(tBatchEnd - tBatchStart).count() << "s" << std::endl;

    SpatialJoinRenderer *loopRenderer = new SpatialJoinRenderer();
    loopRenderer->render(base, launchDim);
    warmUp(loopRenderer);
    auto tLoopStart = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < ins.size(); i++) {
        loopRenderer->appendObject(Set::A, ins[i], firstId + (int)i);
        loopRenderer->addObject(Set::A, ins[i]);
    }
    auto tLoopEnd = std::chrono::high_resolution_clock::now();
    std::cout << "#batch-insert: LOOP path wall-clock (K sequential single-object calls) = "
               << std::chrono::duration<double>(tLoopEnd - tLoopStart).count() << "s" << std::endl;

    std::vector<TriangleMesh> all = base;
    all.insert(all.end(), warm.begin(), warm.end());
    all.insert(all.end(), ins.begin(), ins.end());
    std::cout << "#batch-insert: self-joining BATCH renderer's live state..." << std::endl;
    batchRenderer->query(all, true, false, "");
    std::cout << "#batch-insert: self-joining LOOP renderer's live state..." << std::endl;
    loopRenderer->query(all, true, false, "");
    SpatialJoinRenderer *freshRenderer = new SpatialJoinRenderer();
    freshRenderer->render(all, launchDim);
    std::cout << "#batch-insert: self-joining FRESH from-scratch renderer over the same " << all.size() << " objects..." << std::endl;
    freshRenderer->query(all, true, false, "");
    std::cout << "#batch-insert: DONE (BATCH, LOOP, and FRESH pair counts above should match exactly)." << std::endl;
    return 0;
  }

} // namespace rtspatial3d
