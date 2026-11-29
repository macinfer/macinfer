# macinfer-golden: writes the golden tokens of the greedy gate with the CPU runner (milestone 3).
add_executable(macinfer-golden main.cpp)
target_link_libraries(macinfer-golden PRIVATE macinfer_engine macinfer_options)
