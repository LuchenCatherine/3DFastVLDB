#include "cpu_cgal2.h"

int main(int ac, char **av) {


    if (ac < 2) {

        std::cout << "Please provide the folder for all models!" << std::endl;
        return 0;
      }
      else if (ac < 3) {
        std::cout << "Please provide the path of the query model!" << std::endl;
      }
      else if (ac < 4) {
        std::cout << "Please provide the launch dimension!" << std::endl;
        return 0;
      }
      else if (ac < 5) {
        std::cout << "Please provide the face threshold!" << std::endl;
        return 0;
      }

      // A set of meshes for spatial join
      std::string organ_path = std::string(av[1]);
      std::string query_path = std::string(av[2]);
      const int launchDim = std::atoi(av[3]);
      const int face_threshold = std::atoi(av[4]);

    std::ofstream outFile("CGALoutput.txt");
    
    CGALQueryEngine cqe;
    cqe.load_rendered_model(organ_path, face_threshold);
    cqe.render();

    cqe.load_query_model(query_path);
    cqe.query();
    
    outFile.close();

    return 0;
}