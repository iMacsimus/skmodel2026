cmake_minimum_required(VERSION 3.19)
project(skmodel2026 LANGUAGES CXX ISPC)

set(CMAKE_CXX_STANDARD 11)

option(FORCE_DEBUGINFO OFF)
option(FAST_MATH OFF)

if (FORCE_DEBUGINFO)
  add_compile_options(-g)
endif()

if (FAST_MATH)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:$<$<CONFIG:Release>:-ffast-math>>)
endif()
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:$<$<CONFIG:Release>:-march=native>>)
add_library(ispc_lib STATIC vectorized.ispc)

set_target_properties(ispc_lib PROPERTIES
    ISPC_HEADER_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated_headers"
    LINKER_LANGUAGE CXX
)

target_include_directories(ispc_lib PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated_headers>
)

find_package(OpenMP REQUIRED)

add_executable(sequential sequential.cpp)
target_link_libraries(sequential PUBLIC ispc_lib OpenMP::OpenMP_CXX)