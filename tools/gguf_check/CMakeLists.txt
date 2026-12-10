cmake_minimum_required(VERSION 3.16)
project(dfn_gguf_check C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../ggml ${CMAKE_CURRENT_BINARY_DIR}/ggml)

add_executable(gguf_check main.cpp)
target_link_libraries(gguf_check PRIVATE ggml)