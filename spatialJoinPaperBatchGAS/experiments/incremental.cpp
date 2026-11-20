// Insert cost: add objects one at a time to a built set-A index, then
// self-join the final set (compare with a from-scratch join).

#include "experiments/experiments.h"

namespace rtspatial3d {

  int runIncrementalExperiment(int ac, char **av)
  {
    if (ac < 6) {
      std::cout << "Usage: " << av[0]
                 << " --incremental-experiment <setA_base_folder> <launchDim> <face_threshold> <obj_to_add.off> [<obj2_to_add.off> ...]"
                 << std::endl;
      return 0;
    }
    std::string setA_path = std::string(av[2]);
    const int launchDim = std::atoi(av[3]);
    const int face_threshold = std::atoi(av[4]);

    SpatialJoinRenderer *sjrenderer = new SpatialJoinRenderer();

    std::vector<std::string> setA_paths;
    for (fs::directory_entry& AS : fs::directory_iterator(setA_path))
        setA_paths.push_back(AS.path().string());
    std::sort(setA_paths.begin(), setA_paths.end());

    std::vector<TriangleMesh> setA_models;
    std::vector<std::string> setA_names;
    for (const std::string& file_path : setA_paths) {
        TriangleMesh model1;
        model1.addTriangleMesh(file_path);
        if (model1.index.size() < face_threshold) continue;
        setA_models.push_back(model1);
        setA_names.push_back(fs::path(file_path).stem().string());
    }

    std::cout << "#incremental: base set A has " << setA_models.size() << " objects" << std::endl;
    sjrenderer->render(setA_models, launchDim);

    int nextMeshId = (int)setA_models.size();
    std::vector<TriangleMesh> addedModels;
    std::vector<std::string> addedNames;
    for (int i = 5; i < ac; i++) {
        std::string addPath = std::string(av[i]);

        auto tParseStart = std::chrono::high_resolution_clock::now();
        TriangleMesh newModel;
        newModel.addTriangleMesh(addPath);
        auto tParseEnd = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> parseDuration = tParseEnd - tParseStart;

        std::cout << "#incremental: adding object " << addPath
                   << " (" << newModel.index.size() << " triangles)" << std::endl;
        std::cout << "#incremental: FILE I/O + OFF PARSE took " << parseDuration.count() << " seconds" << std::endl;

        auto tAppendStart = std::chrono::high_resolution_clock::now();
        sjrenderer->appendObject(Set::A, newModel, nextMeshId);
        auto tAppendEnd = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> appendDuration = tAppendEnd - tAppendStart;
        std::cout << "#incremental: MERGED-BUFFER APPEND took " << appendDuration.count() << " seconds" << std::endl;

        sjrenderer->addObject(Set::A, newModel);
        addedModels.push_back(newModel);
        addedNames.push_back(fs::path(addPath).stem().string());
        nextMeshId++;

        double totalAddedSeconds = parseDuration.count() + appendDuration.count();
        std::cout << "#incremental: TOTAL extra cost so far (parse + merge-append; GAS/IAS reported above) = "
                   << totalAddedSeconds << " seconds (excl. GAS/IAS line above)" << std::endl;
    }

    std::vector<TriangleMesh> allModels = setA_models;
    allModels.insert(allModels.end(), addedModels.begin(), addedModels.end());
    std::vector<std::string> allNames = setA_names;
    allNames.insert(allNames.end(), addedNames.begin(), addedNames.end());
    sjrenderer->names(Set::A) = allNames;
    sjrenderer->names(Set::B) = allNames;
    std::cout << "#incremental: verifying against full self-join over all " << allModels.size() << " objects..." << std::endl;
    sjrenderer->query(allModels, true, false, "incremental_verify_pairs.csv");

    return 0;
  }

} // namespace rtspatial3d
