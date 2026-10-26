cmake_minimum_required(VERSION 3.19)
project(skmodel2026 LANGUAGES CXX ISPC)

set(CMAKE_CXX_STANDARD 11)

option(VECTORIZED "Use ISPC vectorized implementation" OFF)

option(USE_DOUBLE "Use double precision" OFF)
if (USE_DOUBLE)
  add_compile_definitions(USE_DOUBLE)
endif()

set(VECTORIZED_LIB "")
if (VECTORIZED)
  add_compile_definitions(vectorized)
  add_library(ispc_lib STATIC vectorized.ispc)
  set_target_properties(ispc_lib PROPERTIES
      ISPC_HEADER_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated_headers"
      LINKER_LANGUAGE CXX
  )

  target_include_directories(ispc_lib PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated_headers>
  )
  set(VECTORIZED_LIB ispc_lib)
endif()
  

find_package(OpenMP REQUIRED)
add_executable(main main.cpp seq.cpp)
target_link_libraries(main PUBLIC ${VECTORIZED_LIB} OpenMP::OpenMP_CXX)