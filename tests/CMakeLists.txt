add_executable(test_frontend test_frontend.cpp)
target_link_libraries(test_frontend PRIVATE dfn_core)
target_compile_definitions(test_frontend PRIVATE DFN_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden")
add_test(NAME frontend COMMAND test_frontend)

add_executable(test_ops test_ops.cpp)
target_link_libraries(test_ops PRIVATE dfn_core)
target_compile_definitions(test_ops PRIVATE DFN_OPS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden/ops")
add_test(NAME ops COMMAND test_ops)

add_executable(test_model test_model.cpp)
target_link_libraries(test_model PRIVATE dfn_core)
target_compile_definitions(test_model PRIVATE
  DFN_MODEL_DIR="${CMAKE_SOURCE_DIR}/model/gguf")
add_test(NAME model COMMAND test_model)
add_executable(test_graph test_graph.cpp)
target_link_libraries(test_graph PRIVATE dfn_core)
add_test(NAME graph_v2 COMMAND test_graph
  ${CMAKE_SOURCE_DIR}/model/gguf/dfn2-f32.gguf ${CMAKE_SOURCE_DIR}/tests/golden/model/v2)
add_test(NAME graph_v3 COMMAND test_graph
  ${CMAKE_SOURCE_DIR}/model/gguf/dfn3-f32.gguf ${CMAKE_SOURCE_DIR}/tests/golden/model/v3)
add_executable(test_enhance test_enhance.cpp)
target_link_libraries(test_enhance PRIVATE dfn_core)
target_compile_definitions(test_enhance PRIVATE DFN_MODEL_DIR="${CMAKE_SOURCE_DIR}/model/gguf")
add_test(NAME enhance COMMAND test_enhance)
add_test(NAME graph_v1 COMMAND test_graph
  ${CMAKE_SOURCE_DIR}/model/gguf/dfn1-f32.gguf ${CMAKE_SOURCE_DIR}/tests/golden/model/v1)
add_executable(test_streaming test_streaming.cpp)
target_link_libraries(test_streaming PRIVATE dfn_core)
target_compile_definitions(test_streaming PRIVATE DFN_MODEL_DIR="${CMAKE_SOURCE_DIR}/model/gguf")
add_test(NAME streaming COMMAND test_streaming)
if(DFN_BUILD_VST3)
    find_program(PLUGINVAL_EXECUTABLE pluginval)
    if(PLUGINVAL_EXECUTABLE)
        add_test(NAME vst3_pluginval
                 COMMAND ${PLUGINVAL_EXECUTABLE} --strictness-level 5 --sample-rates 48000
                         ${CMAKE_BINARY_DIR}/VST3/Release/dfn_effect.vst3)
        set_tests_properties(vst3_pluginval PROPERTIES TIMEOUT 900)
    endif()
endif()