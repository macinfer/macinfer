# Reusable interactive CLI helpers live in macinfer_engine so unit tests link them directly.
target_sources(macinfer_engine PRIVATE
  prompt.cpp
  interactive.cpp
)

# The command-line program. The binary is build/<preset>/src/cli/macinfer.
add_executable(macinfer main.cpp)
# libedit, part of macOS, gives `macinfer chat` line editing and history.
target_link_libraries(macinfer PRIVATE macinfer_engine macinfer_options edit)
install(TARGETS macinfer RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
