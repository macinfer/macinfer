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
