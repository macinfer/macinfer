# Third-party code. CMake downloads each dependency at a pinned release into the build folder.
# To change a version, change its tag here and configure again.
include(FetchContent)

# metal-cpp: Apple's header-only C++ wrapper for Metal.
# The repository has no CMake project. SOURCE_SUBDIR names a folder that does not exist,
# so CMake downloads the files and does not try to build them.
FetchContent_Declare(metalcpp
  GIT_REPOSITORY https://github.com/apple/metal-cpp.git
  GIT_TAG        release/metal-cpp_macOS27.0.1_iOS27.0.1
  GIT_SHALLOW    TRUE
  SOURCE_SUBDIR  no-cmake-project)

# nlohmann/json: reads config.json, tokenizer.json and safetensors headers.
set(JSON_Install OFF CACHE BOOL "" FORCE)
FetchContent_Declare(nlohmann_json
  URL      https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
  SYSTEM
  EXCLUDE_FROM_ALL)

# PCRE2: the tokenizer pre-split needs Unicode classes such as \p{L}.
# PCRE2 builds its JIT only on request. Without it, every match runs in the interpreter and
# the tokenizer is 2.3 times slower (bench/README.md, "Tokenizer").
set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "" FORCE)
set(PCRE2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(PCRE2_SUPPORT_UNICODE ON CACHE BOOL "" FORCE)
set(PCRE2_SUPPORT_JIT ON CACHE BOOL "" FORCE)
FetchContent_Declare(pcre2
  GIT_REPOSITORY https://github.com/PCRE2Project/pcre2.git
  GIT_TAG        pcre2-10.49
  GIT_SHALLOW    TRUE
  SYSTEM
  EXCLUDE_FROM_ALL)

# cpp-httplib: the HTTP server of `macinfer serve` (header-only). It listens on 127.0.0.1
# only, so TLS and compression stay off, and the build links no system library for them.
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZSTD_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(httplib
  GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
  GIT_TAG        v0.65.0
  GIT_SHALLOW    TRUE
  SYSTEM
  EXCLUDE_FROM_ALL)

FetchContent_MakeAvailable(metalcpp nlohmann_json pcre2 httplib)

# The target that MacInfer code links to get the metal-cpp headers and the Apple frameworks.
# CoreGraphics is on the list because a command-line tool gets no default Metal device without it.
# IOKit reads the GPU core count from the I/O registry (metal/device.cpp).
add_library(metalcpp INTERFACE)
target_include_directories(metalcpp SYSTEM INTERFACE "${metalcpp_SOURCE_DIR}")
target_link_libraries(metalcpp INTERFACE
  "-framework Metal"
  "-framework Foundation"
  "-framework CoreGraphics"
  "-framework IOKit")

if(MACINFER_BUILD_TESTS)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.18.0
    GIT_SHALLOW    TRUE
    SYSTEM
    EXCLUDE_FROM_ALL)
  FetchContent_MakeAvailable(googletest)
endif()
