cmake_minimum_required(VERSION 3.20)
project(AI LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# MSVC 特有编译选项（对应原 vcxproj 的 /utf-8 /O2）
if(MSVC)
    add_compile_options(/utf-8)
    add_compile_options(/W3)
    # Release 优化保留，Debug 不加 /O2
    add_compile_options($<$<CONFIG:Release>:/O2>)
endif()

add_executable(AI
    哎.cpp
    NN_main.cpp
)

# 头文件目录（让 IDE 能索引）
target_include_directories(AI PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# 控制台子系统（对应原 vcxproj 的 SubSystem>Console）
set_target_properties(AI PROPERTIES
    WIN32_EXECUTABLE OFF
)
