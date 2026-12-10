add_library(dfn_core STATIC
  enhance.cpp
  fft.cpp
  frontend.cpp
  graph.cpp
  model.cpp
  ops.cpp
  streaming.cpp
  wav.cpp
)
target_include_directories(dfn_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(dfn_core PUBLIC pocketfft dfn_warnings ggml)