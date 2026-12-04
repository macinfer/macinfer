# Profiling: the profile file and its report (milestone 3; design doc: Profiling), and the
# measurement of `macinfer bench` (ADR-086).

# The prompt of `macinfer bench` goes into the program, so a Homebrew install needs no file.
# CMake configures again when p1024.txt changes.
set(MACINFER_BENCH_PROMPT_FILE "${PROJECT_SOURCE_DIR}/bench/prompts/p1024.txt")
file(READ "${MACINFER_BENCH_PROMPT_FILE}" MACINFER_BENCH_PROMPT)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${MACINFER_BENCH_PROMPT_FILE}")
configure_file(bench_prompt.cpp.in "${CMAKE_CURRENT_BINARY_DIR}/bench_prompt.cpp" @ONLY)

target_sources(macinfer_engine PRIVATE
  profile.cpp
  bench.cpp
  "${CMAKE_CURRENT_BINARY_DIR}/bench_prompt.cpp"
)
