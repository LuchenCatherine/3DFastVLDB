// TriangleMesh helpers: OFF file loading and cube construction.

#include <map>
#include <mutex>
#include <unordered_map>
#include "renderer/SpatialJoinRenderer2.h"
#include "partition/partition.h"
#include "edge_dedup/edge_dedup.h"
#include <cstdlib>

#include <algorithm>
#include <unordered_set>
#include <omp.h>

namespace rtspatial3d {

      //! add aligned cube with front-lower-left corner and size
    void TriangleMesh::addCube(const vec3f &center, const vec3f &size)
    {
        affine3f xfm;
        xfm.p = center - 0.5f*size;
        xfm.l.vx = vec3f(size.x,0.f,0.f);
        xfm.l.vy = vec3f(0.f,size.y,0.f);
        xfm.l.vz = vec3f(0.f,0.f,size.z);
        addUnitCube(xfm);
    }

    /*! add a unit cube (subject to given xfm matrix) to the current
        triangleMesh */
    void TriangleMesh::addUnitCube(const affine3f &xfm)
    {
        int firstVertexID = (int)vertex.size();
        vertex.push_back(xfmPoint(xfm,vec3f(0.f,0.f,0.f)));
        vertex.push_back(xfmPoint(xfm,vec3f(1.f,0.f,0.f)));
        vertex.push_back(xfmPoint(xfm,vec3f(0.f,1.f,0.f)));
        vertex.push_back(xfmPoint(xfm,vec3f(1.f,1.f,0.f)));
        vertex.push_back(xfmPoint(xfm,vec3f(0.f,0.f,1.f)));
        vertex.push_back(xfmPoint(xfm,vec3f(1.f,0.f,1.f)));
        vertex.push_back(xfmPoint(xfm,vec3f(0.f,1.f,1.f)));
        vertex.push_back(xfmPoint(xfm,vec3f(1.f,1.f,1.f)));


        int indices[] = {0,1,3, 2,0,3,
                        5,7,6, 5,6,4,
                        0,4,5, 0,5,1,
                        2,3,7, 2,7,6,
                        1,5,7, 1,7,3,
                        4,0,2, 4,2,6
                        };
        for (int i=0;i<12;i++)
        index.push_back(firstVertexID+vec3i(indices[3*i+0],
                                            indices[3*i+1],
                                            indices[3*i+2]));
    }

    // OFF Loader
    void TriangleMesh::addTriangleMesh(const std::string& off_file_path)
    {
        // RTSJ_GROUP_BY_PREFIX=1 (default off): objects whose file names share
        // the prefix before "__" form one batching group (see Leaf::group)
        static const bool groupByPrefix = std::getenv("RTSJ_GROUP_BY_PREFIX") && std::atoi(std::getenv("RTSJ_GROUP_BY_PREFIX")) != 0;
        if (groupByPrefix) {
            static std::map<std::string, int> ids;
            std::string base = off_file_path.substr(off_file_path.find_last_of('/') + 1);
            const size_t cut = base.find("__");
            if (cut != std::string::npos) {
                // main2 loads files in an OpenMP parallel loop: guard the shared table
                static std::mutex idsMutex;
                std::lock_guard<std::mutex> lock(idsMutex);
                const std::string key = base.substr(0, cut);
                auto it = ids.find(key);
                group = it != ids.end() ? it->second : (ids[key] = (int)ids.size());
            }
        }
        std::ifstream ifs(off_file_path, std::ifstream::in);

        std::string line;
        int numv_value = 0, numtri_value = 0;
        int linesReadCounter = 0;

        int cur_vertex = 0, cur_tri = 0;

        // strtof/strtol tokenizing: per-line stringstream dominates load
        // time at hundreds of thousands of objects.
        while (ifs.good() && !ifs.eof() && std::getline(ifs, line)){
        if (linesReadCounter == 0) {linesReadCounter ++; continue;}
        if (line == "") continue;

        const char* p = line.c_str();
        char* end;

        if (linesReadCounter == 1){
            numv_value = (int)strtol(p, &end, 10); p = end;
            numtri_value = (int)strtol(p, &end, 10); p = end;
            linesReadCounter ++;
            continue;
        }

        if (cur_vertex < numv_value)
        {
            float x = strtof(p, &end); p = end;
            float y = strtof(p, &end); p = end;
            float z = strtof(p, &end); p = end;
            vertex.push_back(vec3f(x, y, z));
            cur_vertex++;
        }
        else if (cur_tri < numtri_value)
        {
            int face_num_v = (int)strtol(p, &end, 10); p = end;

            if (face_num_v != 3) {
                printf("face_num_v: %d,line: %d\n", face_num_v, linesReadCounter);
            throw std::runtime_error("Not a triangle mesh!");
            }
            int idx_x = (int)strtol(p, &end, 10); p = end;
            int idx_y = (int)strtol(p, &end, 10); p = end;
            int idx_z = (int)strtol(p, &end, 10); p = end;
            index.push_back(vec3i(idx_x, idx_y, idx_z));
            cur_tri++;
        }

        linesReadCounter++;

        }// File Line Stream Loop

        ifs.close();

    }

} // namespace rtspatial3d
