cmake_minimum_required(VERSION 3.2)
set(CMAKE_CXX_STANDARD 11)
add_compile_options($<$<CONFIG:Release>:-ffast-math>)

project(skmodel2026)

add_executable(sequential sequential.cpp)