# Builds Metal Shading Language files into a .metallib file.
#
# The Metal compiler comes with full Xcode plus the Metal toolchain component.
# The Command Line Tools alone do not have it. If it is missing, the kernels are
# not built and the C++ side still builds.
#
# The usual call is "xcrun -sdk macosx metal". xcrun keeps a lookup cache in
# $TMPDIR/xcrun_db. A stale entry in it can send that call to the stand-in
# metal of XcodeDefault.xctoolchain, which only prints "missing Metal
# Toolchain", while the Metal toolchain is installed. "xcrun --find metal" uses
# another cache key and still finds the real compiler. So when the usual call
# fails, this file runs the compilers by the paths that --find gives, and it
# names the fix: "xcrun --kill-cache".
#
# It sets:
#   MACINFER_HAVE_METAL_COMPILER   ON when a Metal compiler works
#   MACINFER_METAL_COMMAND         the command that compiles .metal to .air
#   MACINFER_METALLIB_COMMAND      the command that links .air to .metallib

set(MACINFER_HAVE_METAL_COMPILER OFF)

execute_process(
  COMMAND xcrun -sdk macosx metal --version
  RESULT_VARIABLE _macinfer_metal_result
  OUTPUT_QUIET
  ERROR_QUIET)

if(_macinfer_metal_result EQUAL 0)
  set(MACINFER_HAVE_METAL_COMPILER ON)
  set(MACINFER_METAL_COMMAND xcrun -sdk macosx metal)
  set(MACINFER_METALLIB_COMMAND xcrun -sdk macosx metallib)
else()
  execute_process(
    COMMAND xcrun --find metal
    RESULT_VARIABLE _macinfer_find_metal_result
    OUTPUT_VARIABLE _macinfer_metal_path
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  execute_process(
    COMMAND xcrun --find metallib
    RESULT_VARIABLE _macinfer_find_metallib_result
    OUTPUT_VARIABLE _macinfer_metallib_path
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(_macinfer_find_metal_result EQUAL 0 AND _macinfer_find_metallib_result EQUAL 0)
    execute_process(
      COMMAND "${_macinfer_metal_path}" --version
      RESULT_VARIABLE _macinfer_metal_path_result
      OUTPUT_QUIET
      ERROR_QUIET)
    execute_process(
      COMMAND "${_macinfer_metallib_path}" --version
      RESULT_VARIABLE _macinfer_metallib_path_result
      OUTPUT_QUIET
      ERROR_QUIET)
    if(_macinfer_metal_path_result EQUAL 0 AND _macinfer_metallib_path_result EQUAL 0)
      # xcrun sets SDKROOT for the tools that it runs. The direct call sets it the same way.
      execute_process(
        COMMAND xcrun -sdk macosx --show-sdk-path
        OUTPUT_VARIABLE _macinfer_sdk_path
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
      set(MACINFER_HAVE_METAL_COMPILER ON)
      set(MACINFER_METAL_COMMAND
        "${CMAKE_COMMAND}" -E env "SDKROOT=${_macinfer_sdk_path}" "${_macinfer_metal_path}")
      set(MACINFER_METALLIB_COMMAND
        "${CMAKE_COMMAND}" -E env "SDKROOT=${_macinfer_sdk_path}" "${_macinfer_metallib_path}")
      message(STATUS
        "MacInfer: 'xcrun -sdk macosx metal' failed, but ${_macinfer_metal_path} works. "
        "A stale xcrun cache causes this. The build uses that path. "
        "To fix the cache, run: xcrun --kill-cache")
    endif()
  endif()
endif()

# macinfer_add_metallib(<target>
#   SOURCE   <file.metal>          the one file that the compiler gets
#   OUTPUT   <name>                output file name without the extension
#   INCLUDES <header>...           headers that the source includes
# )
# The output file is ${CMAKE_BINARY_DIR}/<name>.metallib.
function(macinfer_add_metallib target)
  cmake_parse_arguments(ARG "" "SOURCE;OUTPUT" "INCLUDES" ${ARGN})
  if(NOT ARG_SOURCE OR NOT ARG_OUTPUT)
    message(FATAL_ERROR "macinfer_add_metallib needs SOURCE and OUTPUT.")
  endif()

  get_filename_component(_source_dir "${ARG_SOURCE}" DIRECTORY)
  set(_air "${CMAKE_BINARY_DIR}/${ARG_OUTPUT}.air")
  set(_lib "${CMAKE_BINARY_DIR}/${ARG_OUTPUT}.metallib")

  add_custom_command(
    OUTPUT  "${_lib}"
    COMMAND ${MACINFER_METAL_COMMAND} -c "${ARG_SOURCE}" -I "${_source_dir}" -o "${_air}"
    COMMAND ${MACINFER_METALLIB_COMMAND} "${_air}" -o "${_lib}"
    DEPENDS "${ARG_SOURCE}" ${ARG_INCLUDES}
    COMMENT "Building ${ARG_OUTPUT}.metallib"
    VERBATIM)

  add_custom_target(${target} ALL DEPENDS "${_lib}")
endfunction()
