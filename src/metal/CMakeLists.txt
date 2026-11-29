# Metal host side: device, Metal 4 queue, residency sets, pipeline cache (milestones 1 and 5).
target_sources(macinfer_engine PRIVATE
  metal_impl.cpp
  foundation.cpp
  device.cpp
  residency.cpp
  command_queue.cpp
  timestamps.cpp
  pipeline_cache.cpp
  calibrate.cpp
  dispatch.cpp
)
