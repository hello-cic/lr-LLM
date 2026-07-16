cmake_minimum_required(VERSION 3.20)
project(AI LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/utf-8)
    add_compile_options(/W3)
    add_compile_options($<$<CONFIG:Release>:/O2>)
endif()

# ========== 改这里 ==========
# 把 .rc 资源文件加到可执行文件里
add_executable(AI
    哎.cpp
    NN_main.cpp
    app.rc      # <-- 新增这一行
)

target_include_directories(AI PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

set_target_properties(AI PROPERTIES
    WIN32_EXECUTABLE OFF
)