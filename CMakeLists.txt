cmake_minimum_required(VERSION 3.20)
project(audio_filter VERSION 0.1.0 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(LinkerPreference)

find_package(Python3 COMPONENTS Interpreter REQUIRED)

option(DFN_BUILD_TESTS "Build tests" ON)
option(DFN_BUILD_ENGINE "Build the DFN engine (M2+)" OFF)
option(DFN_BUILD_VST3 "Build the VST3 plugin (M5+)" OFF)
option(DFN_USE_SANITIZERS "Build with ASan/UBSan" OFF)

add_library(dfn_warnings INTERFACE)
target_compile_options(dfn_warnings INTERFACE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wshadow -Wpedantic -Wno-unused-parameter>)
if(DFN_USE_SANITIZERS)
  target_compile_options(dfn_warnings INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(dfn_warnings INTERFACE -fsanitize=address,undefined)
endif()

add_subdirectory(third_party)

# Vendored ggml (static, no examples/tests). Release builds keep GGML_NATIVE=OFF
# so one binary runs on any AVX2-capable x86-64 host.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
add_subdirectory(ggml ${CMAKE_BINARY_DIR}/ggml)

add_subdirectory(src/dfn)

if(DFN_BUILD_VST3)
  add_subdirectory(src/plugin)
endif()

if(DFN_BUILD_ENGINE)
  add_subdirectory(src/app)
endif()

if(DFN_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()