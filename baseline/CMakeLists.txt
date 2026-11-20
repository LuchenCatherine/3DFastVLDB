if (POLICY CMP0048)
  cmake_policy(SET CMP0048 NEW)
endif (POLICY CMP0048)

project(CPU_BASELINE)
cmake_minimum_required(VERSION 3.5)

set(CMAKE_CXX_STANDARD 11)

# CGAL
find_package(CGAL REQUIRED)

# Eigen
find_package(Eigen3 REQUIRED NO_MODULE)

# filesystem
find_package(Boost REQUIRED COMPONENTS filesystem)

include_directories(${CMAKE_CURRENT_SOURCE_DIR})

add_executable(cpu_baseline
    cpu_cgal2.cpp
    CGALQueryEngine.cpp
    mymesh.cpp
  )

target_link_libraries(cpu_baseline CGAL::CGAL)
target_link_libraries(cpu_baseline Eigen3::Eigen)
target_link_libraries(cpu_baseline ${Boost_LIBRARIES})



# Full two-set join driver (Table 3 CPU baseline)
add_executable(cpu_join cpu_join.cpp)
target_link_libraries(cpu_join CGAL::CGAL ${Boost_LIBRARIES})
find_package(OpenMP REQUIRED)
target_link_libraries(cpu_join OpenMP::OpenMP_CXX)

# Prototype: split large objects into pieces (Morton order or SpatialGrouper SAH), optionally culling pieces
# with no opposite-set overlap, and write them as OFF input for the GPU engine
add_executable(partition_pieces partition_pieces.cpp)
target_link_libraries(partition_pieces CGAL::CGAL ${Boost_LIBRARIES})
find_package(OpenMP REQUIRED)
target_link_libraries(partition_pieces OpenMP::OpenMP_CXX)
target_include_directories(partition_pieces PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../spatialJoinBatchGAS ${CMAKE_CURRENT_SOURCE_DIR}/../spatialJoinBatchGAS/grouping)
