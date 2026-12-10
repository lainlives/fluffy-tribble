# VST3 plug-in (M5). Configure with -DDFN_BUILD_VST3=ON.

set(SMTG_ENABLE_VST3_PLUGIN_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SMTG_ENABLE_VST3_HOSTING_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SMTG_ENABLE_VSTGUI_SUPPORT OFF CACHE BOOL "" FORCE)
set(SMTG_CREATE_PLUGIN_LINK OFF CACHE BOOL "" FORCE)
# The SDK runs moduleinfotool.exe as a POST_BUILD step to write
# Contents/Resources/moduleinfo.json. That tool loads the plug-in through the hosting
# library and crashes with an access violation on Windows once the model blob is
# linked in (the validator, which actually instantiates and processes, passes 47/47).
# moduleinfo.json is a scanning convenience for hosts, not required to load a VST3,
# so the step is skipped; re-enable with -DSMTG_CREATE_MODULE_INFO=ON. Also see
# docs/M5.md for the open investigation.
set(SMTG_CREATE_MODULE_INFO OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_SOURCE_DIR}/vst3 ${CMAKE_BINARY_DIR}/vst3_sdk)

set(DFN_MODEL_GGUF ${CMAKE_SOURCE_DIR}/model/gguf/dfn2-f16.gguf)
set(DFN_BLOB ${CMAKE_CURRENT_BINARY_DIR}/dfn_model_blob.cpp)
option(DFN_EMBED_MODEL "Embed the DFN model in the plug-in" ON)

if(DFN_EMBED_MODEL AND EXISTS ${DFN_MODEL_GGUF})
    add_custom_command(
        OUTPUT ${DFN_BLOB}
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/gen_model_blob.py
                --gguf ${DFN_MODEL_GGUF} --out ${DFN_BLOB}
        DEPENDS ${DFN_MODEL_GGUF} ${CMAKE_SOURCE_DIR}/scripts/gen_model_blob.py
        COMMENT "Embedding the DeepFilterNet2 model")
else()
    message(STATUS "[dfn] ${DFN_MODEL_GGUF} missing: embedding a stub, the plug-in passes audio through")
    file(WRITE ${DFN_BLOB}
         "// no model available at configure time\n"
         "#include <cstddef>\n"
         "extern \"C\" {\n"
         "extern const unsigned char dfn_model_blob[] = {0};\n"
         "extern const unsigned long dfn_model_blob_size = 0;\n"
         "}\n")
endif()

set(DFN_PLUGIN_SOURCES
    dfn_plugin.cpp
    dfn_plugin.h
    ${DFN_BLOB}
    ${CMAKE_SOURCE_DIR}/vst3/public.sdk/source/vst/vstsinglecomponenteffect.cpp)

smtg_add_vst3plugin(dfn_effect ${DFN_PLUGIN_SOURCES})

if(SMTG_LINUX)
    target_sources(dfn_effect PRIVATE ${CMAKE_SOURCE_DIR}/vst3/public.sdk/source/main/linuxmain.cpp)
elseif(SMTG_WIN)
    target_sources(dfn_effect PRIVATE ${CMAKE_SOURCE_DIR}/vst3/public.sdk/source/main/dllmain.cpp)
endif()
set_target_properties(dfn_effect PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(dfn_effect PRIVATE cxx_std_17)
target_include_directories(dfn_effect PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(dfn_effect PRIVATE sdk dfn_core)

if(SMTG_MAC)
    smtg_target_set_bundle(dfn_effect BUNDLE_IDENTIFIER "com.deepfilternet.vst3" COMPANY_NAME "DeepFilterNet")
endif()
set(IMGUI_DIR ${CMAKE_SOURCE_DIR}/imgui)
add_library(dfn_editor STATIC
    dfn_view.cpp
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp)
target_include_directories(dfn_editor PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${IMGUI_DIR} ${IMGUI_DIR}/backends)
target_link_libraries(dfn_editor PUBLIC sdk)

if(SMTG_LINUX)
    find_package(OpenGL REQUIRED)
    find_package(X11 REQUIRED)
    target_link_libraries(dfn_editor PUBLIC OpenGL::GL X11::X11)
endif()
target_link_libraries(dfn_effect PRIVATE dfn_editor)