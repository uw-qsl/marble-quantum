llvm_canonicalize_cmake_booleans(LLVM_ENABLE_ASSERTIONS)
configure_file(lit.site.cfg.py.in ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py @ONLY)

# lit from the Python environment (PyPI), next to its interpreter.
get_filename_component(_python_bin "${Python_EXECUTABLE}" DIRECTORY)
find_program(MARBLE_LIT lit HINTS "${_python_bin}" NO_DEFAULT_PATH REQUIRED)

# ninja check-marble-lit: every lit test, with the tools from this build tree.
add_custom_target(check-marble-lit
  COMMAND "${MARBLE_LIT}" -sv "${CMAKE_CURRENT_BINARY_DIR}"
  DEPENDS marble-opt marble-reduce marble-lsp-server marble-translate marblec
  USES_TERMINAL)
