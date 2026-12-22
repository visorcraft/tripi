cmake_minimum_required(VERSION 3.16)
project(tripi_example_consumer LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# Resolve TriPi via its relocatable CMake config package (TriPiConfig.cmake).
find_package(TriPi 1.15 REQUIRED CONFIG)

if(NOT TARGET TriPi::engine)
    message(FATAL_ERROR "TriPiConfig.cmake did not define imported target TriPi::engine")
endif()

message(STATUS "Found TriPi ${TriPi_VERSION}")
message(STATUS "  TriPi_PREFIX      = ${TriPi_PREFIX}")
message(STATUS "  TriPi_INCLUDE_DIR = ${TriPi_INCLUDE_DIR}")
message(STATUS "  TriPi_LIBRARY_DIR = ${TriPi_LIBRARY_DIR}")
message(STATUS "  TriPi_SHADER_DIR  = ${TriPi_SHADER_DIR}")
message(STATUS "  TriPi_RECIPE_DIR  = ${TriPi_RECIPE_DIR}")

add_executable(tripi_consumer_cmake main.c)
target_link_libraries(tripi_consumer_cmake PRIVATE TriPi::engine)
target_compile_options(tripi_consumer_cmake PRIVATE -Wall -Wextra -Werror)

# Optionally also build the exact same external C consumer via pkg-config (tripi.pc).
option(TRIPI_EXAMPLE_BUILD_PKGCONFIG "Also build an executable linked via pkg-config tripi.pc" OFF)
if(TRIPI_EXAMPLE_BUILD_PKGCONFIG)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(TRIPI_PC REQUIRED IMPORTED_TARGET tripi>=1.15)
    add_executable(tripi_consumer_pkgconfig main.c)
    target_link_libraries(tripi_consumer_pkgconfig PRIVATE PkgConfig::TRIPI_PC)
    target_compile_options(tripi_consumer_pkgconfig PRIVATE -Wall -Wextra -Werror)
    set_target_properties(tripi_consumer_pkgconfig PROPERTIES
        BUILD_RPATH "${TRIPI_PC_LIBRARY_DIRS}"
    )
endif()
