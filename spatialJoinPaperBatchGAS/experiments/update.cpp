// Update round trip: join, insert one object, join, remove it, join.
// --update-experiment updates set A, --update-experiment-b set B; the other
// set's index is never touched. Each join's pairs go to update_*_pairs.csv.

#include "experiments/experiments.h"

namespace rtspatial3d {

  int runUpdateExperiment(int ac, char **av)
  {
    const Set upd = std::string(av[1]) == "--update-experiment-b" ? Set::B : Set::A;
    if (ac < 6) {
      std::cout << "Usage: " << av[0]
                 << " " << av[1] << " <setA_folder> <setB_folder> <launchDim> <obj_to_add.off>" << std::endl;
      return 0;
    }
    const std::string setA_path = av[2], setB_path = av[3], addPath = av[5];
    const int launchDim = std::atoi(av[4]);

    auto loadFolder = [](const std::string& dir, std::vector<TriangleMesh>& models, std::vector<std::string>& names) {
        std::vector<std::string> paths;
        for (fs::directory_entry& e : fs::directory_iterator(dir)) paths.push_back(e.path().string());
        std::sort(paths.begin(), paths.end());
        models.resize(paths.size());
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < (int)paths.size(); i++) models[i].addTriangleMesh(paths[i]);
        for (const std::string& p : paths) names.push_back(fs::path(p).stem().string());
    };
    std::vector<TriangleMesh> setA_models, setB_models;
    std::vector<std::string> setA_names, setB_names;
    loadFolder(setA_path, setA_models, setA_names);
    loadFolder(setB_path, setB_models, setB_names);
    std::cout << "#update: set A " << setA_models.size() << " objects, set B " << setB_models.size() << " objects"
               << (upd == Set::B ? " (updating set B)" : "") << std::endl;

    SpatialJoinRenderer *sjrenderer = new SpatialJoinRenderer();
    // RTSJ_UPDATE_WARMUP=<obj.off>: insert this object first and report its time
    // separately (WARMUP INSERT). A build allocates the ray buffers to fit, so the
    // first insert after it pays a one-time buffer growth; later growths happen
    // only every 25% of new data (factor 1.25). Separating the two shows the
    // typical per-insert cost apart from that one-time cost; the insert-stream
    // experiment measures both together over many inserts.
    const char* warmupPath = std::getenv("RTSJ_UPDATE_WARMUP");
    sjrenderer->names(Set::A) = setA_names;
    sjrenderer->names(Set::B) = setB_names;
    std::vector<std::string>& updNames = sjrenderer->names(upd);
    if (warmupPath) updNames.push_back(fs::path(warmupPath).stem().string());
    updNames.push_back(fs::path(addPath).stem().string()); // id of the object inserted below

    sjrenderer->render(setA_models, launchDim);
    std::cout << "#update: ---- base join ----" << std::endl;
    sjrenderer->query(setB_models, false, false, "update_base_pairs.csv");

    int nextId = (int)(upd == Set::A ? setA_models : setB_models).size();
    if (warmupPath) {
      TriangleMesh warmup;
      warmup.addTriangleMesh(warmupPath);
      std::cout << "#update: ---- warm-up insert " << warmupPath << " as object " << nextId << " ----" << std::endl;
      auto tW = std::chrono::high_resolution_clock::now();
      sjrenderer->appendObject(upd, warmup, nextId);
      sjrenderer->addObject(upd, warmup);
      std::cout << "#update: WARMUP INSERT total " << std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tW).count() << " s" << std::endl;
      nextId++;
      sjrenderer->queryResident("update_base_pairs.csv");
    }

    TriangleMesh newModel;
    newModel.addTriangleMesh(addPath);
    const int newId = nextId;
    std::cout << "#update: ---- insert " << addPath << " (" << newModel.index.size() << " triangles) as set-"
               << (upd == Set::A ? "A" : "B") << " object " << newId << " ----" << std::endl;
    auto tIns = std::chrono::high_resolution_clock::now();
    sjrenderer->appendObject(upd, newModel, newId);
    auto tAppend = std::chrono::high_resolution_clock::now();
    sjrenderer->addObject(upd, newModel);
    auto tInsEnd = std::chrono::high_resolution_clock::now();
    std::cout << "#update: INSERT total " << std::chrono::duration<double>(tInsEnd - tIns).count()
               << " s (ray-buffer append " << std::chrono::duration<double>(tAppend - tIns).count()
               << " s + index update " << std::chrono::duration<double>(tInsEnd - tAppend).count() << " s)" << std::endl;
    for (int r = 0; r < 3; r++) sjrenderer->queryResident("update_after_insert_pairs.csv");

    std::cout << "#update: ---- remove object " << newId << " ----" << std::endl;
    auto tRem = std::chrono::high_resolution_clock::now();
    sjrenderer->removeObject(upd, newId);
    auto tRemEnd = std::chrono::high_resolution_clock::now();
    std::cout << "#update: REMOVE total " << std::chrono::duration<double>(tRemEnd - tRem).count() << " s" << std::endl;
    for (int r = 0; r < 3; r++) sjrenderer->queryResident("update_after_remove_pairs.csv");
    // Optionally also remove a bulk-loaded object (e.g. a partitioned one).
    if (const char* e = std::getenv("RTSJ_UPDATE_REMOVE_ORIGINAL")) {
      const int origId = std::atoi(e);
      std::cout << "#update: ---- remove original object " << origId << " ----" << std::endl;
      auto tRo = std::chrono::high_resolution_clock::now();
      sjrenderer->removeObject(upd, origId);
      auto tRoEnd = std::chrono::high_resolution_clock::now();
      std::cout << "#update: REMOVE ORIGINAL total " << std::chrono::duration<double>(tRoEnd - tRo).count() << " s" << std::endl;
      for (int r = 0; r < 3; r++) sjrenderer->queryResident("update_after_remove_original_pairs.csv");
    }
    return 0;
  }

} // namespace rtspatial3d
