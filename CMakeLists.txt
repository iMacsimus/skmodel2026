cmake_minimum_required(VERSION 3.19)
project(skmodel2026 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)

option(USE_DOUBLE "Use double precision" OFF)
if (USE_DOUBLE)
  add_compile_definitions(USE_DOUBLE)
endif()

find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)

add_executable(main-openmp main-openmp.cpp seq.cpp)
target_link_libraries(main-openmp PUBLIC OpenMP::OpenMP_CXX)

add_executable(mpi-demo mpi-demo.cpp)
target_link_libraries(mpi-demo PRIVATE MPI::MPI_CXX)