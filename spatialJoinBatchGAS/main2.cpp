// ======================================================================== //
// Copyright 2018-2019 Ingo Wald                                            //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

// Modified for 3D-RTSJ, starting from Ingo Wald's OptiX 7 course (Apache-2.0).

// CLI driver for the batched-GAS spatial join and its experiment modes.
//
//   <setA_folder> <setB_folder_or_file> <launchDim> <face_threshold>
//       [<numRuns>=1] [<warmupRuns>=0] [<extra_query> ...]
//       Join set A against set B (same folder for both = self join); objects
//       with fewer than face_threshold triangles are skipped. Each extra query
//       set is joined once after the measured runs. Writes our_pairs.csv.
//   --incremental-experiment <setA_folder> <launchDim> <face_threshold> <obj.off> [...]
//       Cost of inserting single objects into a built index, then a self-join check.
//   --update-experiment <setA_folder> <setB_folder> <launchDim> <obj.off>
//       Join, insert one object into set A, join, remove it, join (set B index reused).
//   --update-experiment-b <setA_folder> <setB_folder> <launchDim> <obj.off>
//       The same, updating set B (set A index reused).
//   --update-random-experiment <setA_folder> <setB_folder> <launchDim> <insert_folder> <numDeletes> [<seed>=1]
//       Insert a folder of objects into set A one at a time, then delete random
//       original objects one at a time; per-step times, medians, and a check
//       against a fresh build of the survivors.
//   --insert-stream-experiment <setA_folder> <setB_folder> <launchDim> <insert_folder> [<queryEvery>=1]
//       Insert a folder of objects one at a time, querying set B periodically.
//   --removal-experiment <setA_folder> <launchDim> <face_threshold> [<checkpointEvery>=1] [<maxRemovals>=-1] [<reverse:0|1>]
//       Remove objects one at a time; checkpoints compare against a fresh build.
//   --batch-insert-experiment <setA_folder> <insert_folder> <launchDim> <face_threshold> <K>
//       One batched insert of K objects vs. K single inserts vs. a fresh build.
//   --batch-removal-experiment <setA_folder> <launchDim> <face_threshold> <K>
//       One batched removal of K objects vs. K single removals vs. a fresh build.
//   --raygen-mode-experiment <setA_folder> <setB_folder_or_file> <launchDim> <face_threshold> [<reps>=5]
//       One combined launch (both ray directions) vs. two single-direction launches.
//
// Environment variables read here:
//   RTSJ_UPDATE_REMOVE_ORIGINAL=<id>  --update-experiment[-b] also removes original object <id>
//   RTSJ_STREAM_SHUFFLE=<seed>        --insert-stream-experiment shuffles the insert order

#include "experiments/experiments.h"
#include <unistd.h>

namespace rtspatial3d {

  extern "C" int main(int ac, char **av)
  {
    // Use passive OpenMP waiting: libgomp's default spin-wait makes the many tiny
    // parallel regions of small queries stall behind any other running process.
    // libgomp reads the variable at load time, so set it and re-exec once; an
    // explicit OMP_WAIT_POLICY is respected.
    if (std::getenv("OMP_WAIT_POLICY") == nullptr) {
      setenv("OMP_WAIT_POLICY", "passive", 1);
      execv("/proc/self/exe", av);
      // exec failed: continue with the default policy
    }
    try {
      const std::string mode = ac >= 2 ? std::string(av[1]) : std::string();
      if (mode == "--incremental-experiment")   return runIncrementalExperiment(ac, av);
      if (mode == "--update-experiment" || mode == "--update-experiment-b") return runUpdateExperiment(ac, av);
      if (mode == "--update-random-experiment") return runUpdateRandomExperiment(ac, av);
      if (mode == "--insert-stream-experiment") return runInsertStreamExperiment(ac, av);
      if (mode == "--removal-experiment")       return runRemovalExperiment(ac, av);
      if (mode == "--batch-insert-experiment")  return runBatchInsertExperiment(ac, av);
      if (mode == "--batch-removal-experiment") return runBatchRemovalExperiment(ac, av);
      if (mode == "--raygen-mode-experiment")   return runRaygenModeExperiment(ac, av);
      return runJoin(ac, av);
    } catch (std::runtime_error& e) {
      std::cout << GDT_TERMINAL_RED << "FATAL ERROR: " << e.what()
                << GDT_TERMINAL_DEFAULT << std::endl;
      exit(1);
    }
  }

} // namespace rtspatial3d
