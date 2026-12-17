cmake_minimum_required(VERSION 3.28)

project(MacInfer
  VERSION 0.10.1
  DESCRIPTION "Inference engine for mixture-of-experts models on Apple silicon"
  LANGUAGES CXX)

if(NOT APPLE)
  message(FATAL_ERROR "MacInfer builds on macOS only.")
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MACINFER_BUILD_TESTS "Build the tests in tests/" ON)
option(MACINFER_BUILD_TOOLS "Build the command-line tools in tools/" ON)
option(MACINFER_BUILD_BENCH "Build the benchmarks in bench/" ON)
option(MACINFER_BUILD_KERNELS "Build the Metal 4 kernels in src/kernels/" ON)
option(MACINFER_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(MACINFER_WERROR "Treat compiler warnings as errors" OFF)
option(MACINFER_CLANG_TIDY "Run clang-tidy on each MacInfer source file" OFF)

include(GNUInstallDirs)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
include(dependencies)
include(metallib)

# Compiler flags that every MacInfer target shares. Third-party code does not get them.
add_library(macinfer_options INTERFACE)
target_compile_options(macinfer_options INTERFACE
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
if(MACINFER_WERROR)
  target_compile_options(macinfer_options INTERFACE -Werror)
endif()
if(MACINFER_SANITIZE)
  # The ignore list skips a known false report inside metal-cpp; the file says why.
  target_compile_options(macinfer_options INTERFACE
    -fsanitize=address,undefined -fno-omit-frame-pointer
    "-fsanitize-ignorelist=${CMAKE_SOURCE_DIR}/cmake/ubsan_ignorelist.txt")
  target_link_options(macinfer_options INTERFACE -fsanitize=address,undefined)
endif()

# Set after the dependencies, so that clang-tidy checks MacInfer targets only.
if(MACINFER_CLANG_TIDY)
  find_program(MACINFER_CLANG_TIDY_EXE
    NAMES clang-tidy
    HINTS /opt/homebrew/opt/llvm/bin
    REQUIRED)
  set(CMAKE_CXX_CLANG_TIDY "${MACINFER_CLANG_TIDY_EXE}")
endif()

add_subdirectory(src)

if(MACINFER_BUILD_TOOLS)
  add_subdirectory(tools)
endif()

if(MACINFER_BUILD_BENCH)
  add_subdirectory(bench)
endif()

if(MACINFER_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

install(FILES
  "${CMAKE_SOURCE_DIR}/LICENSE"
  "${CMAKE_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/macinfer")
