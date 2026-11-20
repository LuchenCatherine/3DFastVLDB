#include "experiments/experiments.h"

namespace rtspatial3d {

  // Load a query set from a single model file or a folder of models.
  std::vector<TriangleMesh> loadQuerySet(const std::string& path, int face_threshold)
  {
    std::vector<TriangleMesh> models;
    if (fs::is_directory(path)) {
      for (fs::directory_entry& AS : fs::directory_iterator(path))
      {
        std::string file_path = AS.path().string();
        TriangleMesh model;
        model.addTriangleMesh(file_path);
        if (model.index.size() < face_threshold) continue;
        models.push_back(model);
      }
    } else {
      TriangleMesh model;
      model.addTriangleMesh(path);
      models.push_back(model);
    }
    return models;
  }

} // namespace rtspatial3d
