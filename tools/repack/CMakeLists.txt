# macinfer-repack: writes the expert-major weight file and its index (milestone 2).
add_executable(macinfer-repack main.cpp)
target_link_libraries(macinfer-repack PRIVATE macinfer_engine macinfer_options)
install(TARGETS macinfer-repack RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
