# Core: errors, logging, tensor types, file I/O, weight file readers (milestones 1 and 2).
target_sources(macinfer_engine PRIVATE
  version.cpp
  log.cpp
  tensor_view.cpp
  file_io.cpp
  safetensors.cpp
  quant.cpp
  trace.cpp
  chip_specs.cpp
  memory_stats.cpp
  metallib_path.cpp
  system_info.cpp
)

set_source_files_properties(version.cpp TARGET_DIRECTORY macinfer_engine PROPERTIES
  COMPILE_DEFINITIONS "MACINFER_VERSION=\"${PROJECT_VERSION}\"")
set_source_files_properties(metallib_path.cpp TARGET_DIRECTORY macinfer_engine PROPERTIES
  COMPILE_DEFINITIONS "MACINFER_METALLIB_PATH=\"${CMAKE_BINARY_DIR}/engine.metallib\"")
