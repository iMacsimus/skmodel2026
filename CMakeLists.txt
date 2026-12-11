cmake_minimum_required(VERSION 3.19)
project(skmodel2026 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)

find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)

add_executable(main-seq main-openmp.cpp)

add_executable(main-openmp main-openmp.cpp)
target_compile_definitions(main-openmp PRIVATE USE_OPENMP)
target_link_libraries(main-openmp PUBLIC OpenMP::OpenMP_CXX)

add_executable(main-mpi main-mpi.cpp)
target_link_libraries(main-mpi PUBLIC MPI::MPI_CXX)

add_executable(main-mpi-openmp main-mpi.cpp)
target_compile_definitions(main-mpi-openmp PRIVATE MPI_USE_OPENMP)
target_link_libraries(main-mpi-openmp PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX)
