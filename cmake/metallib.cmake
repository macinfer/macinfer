# Builds Metal Shading Language files into a .metallib file.
#
# The Metal compiler comes with full Xcode plus the Metal toolchain component.
# The Command Line Tools alone do not have it. If it is missing, the kernels are
# not built and the C++ side still builds.

execute_process(
  COMMAND xcrun -sdk macosx metal --version
  RESULT_VARIABLE _macinfer_metal_result
  OUTPUT_QUIET
  ERROR_QUIET)

if(_macinfer_metal_result EQUAL 0)
  set(MACINFER_HAVE_METAL_COMPILER ON)
else()
  set(MACINFER_HAVE_METAL_COMPILER OFF)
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
    COMMAND xcrun -sdk macosx metal -c "${ARG_SOURCE}" -I "${_source_dir}" -o "${_air}"
    COMMAND xcrun -sdk macosx metallib "${_air}" -o "${_lib}"
    DEPENDS "${ARG_SOURCE}" ${ARG_INCLUDES}
    COMMENT "Building ${ARG_OUTPUT}.metallib"
    VERBATIM)

  add_custom_target(${target} ALL DEPENDS "${_lib}")
endfunction()
