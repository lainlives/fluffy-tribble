add_library(dfn_core STATIC
  fft.cpp
  frontend.cpp
  ops.cpp
)
target_include_directories(dfn_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(dfn_core PUBLIC pocketfft dfn_warnings ggml)