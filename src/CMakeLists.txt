# One static library holds the whole engine. Each folder below adds its source files to it.
# The command-line program and the tests link this library.
add_library(macinfer_engine STATIC)

# Code includes headers by their path under src/, for example "experts/slot_pool.hpp".
target_include_directories(macinfer_engine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

target_compile_definitions(macinfer_engine
  PRIVATE MACINFER_VERSION="${PROJECT_VERSION}"
  # Where the build puts the compiled kernels. The file exists only with a Metal compiler.
  PUBLIC  MACINFER_METALLIB_PATH="${CMAKE_BINARY_DIR}/engine.metallib")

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
