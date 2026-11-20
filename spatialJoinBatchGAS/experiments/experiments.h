#pragma once

// Entry points of the command-line modes dispatched by main2.cpp (one file
// each in this folder; see the usage overview in main2.cpp), plus helpers
// they share.

#include "renderer/SpatialJoinRenderer2.h"
#include <boost/filesystem.hpp>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

namespace fs = boost::filesystem;

namespace rtspatial3d {

  int runJoin(int ac, char **av);
  int runIncrementalExperiment(int ac, char **av);
  int runUpdateExperiment(int ac, char **av);
  int runUpdateRandomExperiment(int ac, char **av);
  int runInsertStreamExperiment(int ac, char **av);
  int runRemovalExperiment(int ac, char **av);
  int runBatchInsertExperiment(int ac, char **av);
  int runBatchRemovalExperiment(int ac, char **av);
  int runRaygenModeExperiment(int ac, char **av);

  // Load a query set from a single model file or a folder of models.
  std::vector<TriangleMesh> loadQuerySet(const std::string& path, int face_threshold);

} // namespace rtspatial3d
