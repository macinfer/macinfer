# CPU math: the reference forward pass before the Metal kernels exist (ADR-005).
target_sources(macinfer_engine PRIVATE
  ops.cpp
)
