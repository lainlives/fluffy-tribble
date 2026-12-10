add_executable(test_frontend test_frontend.cpp)
target_link_libraries(test_frontend PRIVATE dfn_core)
target_compile_definitions(test_frontend PRIVATE DFN_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden")
add_test(NAME frontend COMMAND test_frontend)

add_executable(test_ops test_ops.cpp)
target_link_libraries(test_ops PRIVATE dfn_core)
target_compile_definitions(test_ops PRIVATE DFN_OPS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden/ops")
add_test(NAME ops COMMAND test_ops)