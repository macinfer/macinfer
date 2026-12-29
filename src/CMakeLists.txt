# One static library holds the whole engine. Each folder below adds its source files to it.
# The command-line program and the tests link this library.
add_library(macinfer_engine STATIC)

# Code includes headers by their path under src/, for example "experts/slot_pool.hpp".
target_include_directories(macinfer_engine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_compile_definitions(macinfer_engine
  # Where the build puts the compiled kernels. Downstream tests and benchmarks read this macro;
  # engine translation units use core/metallib_path.cpp and core/version.cpp instead so version
  # bumps do not recompile the whole library.
  INTERFACE MACINFER_METALLIB_PATH="${CMAKE_BINARY_DIR}/engine.metallib")

# libcurl, part of macOS, downloads models for `macinfer pull` (hub/http.hpp).
target_link_libraries(macinfer_engine
  PUBLIC  metalcpp nlohmann_json::nlohmann_json pcre2-8-static httplib::httplib curl
  PRIVATE macinfer_options)

add_subdirectory(core)
add_subdirectory(metal)
add_subdirectory(cpu)
add_subdirectory(kernels)
add_subdirectory(experts)
add_subdirectory(model)
add_subdirectory(tokenizer)
add_subdirectory(sampler)
add_subdirectory(generate)
add_subdirectory(profile)
add_subdirectory(server)
add_subdirectory(hub)
add_subdirectory(cli)
