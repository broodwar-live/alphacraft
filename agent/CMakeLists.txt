cmake_minimum_required(VERSION 3.20)
project(alphacraft-agent LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# BWAPI — set BWAPI_DIR to your BWAPI installation
find_path(BWAPI_INCLUDE_DIR BWAPI.h HINTS ${BWAPI_DIR}/include ENV BWAPI_DIR)

add_executable(alphacraft-agent
    src/bot.cpp
    src/bridge.cpp
    src/features.cpp
    src/actions.cpp
)

target_include_directories(alphacraft-agent PRIVATE
    include
    ${BWAPI_INCLUDE_DIR}
)
