# The extension marble_quantum._native: the only target built with exceptions and RTTI, which nanobind needs. It
# includes no LLVM or MLIR header; it reaches the compiler through marble/compiler/Entry.h only.
#
# A wheel's extension is built for Python's stable interface: one file serves Python 3.12 and every later version
# (nanobind's STABLE_ABI). A checkout's own builds stay on the interpreter's own interface, and keep its file name.
if(SKBUILD)
  if(NOT TARGET Python::SABIModule)
    message(FATAL_ERROR "A wheel's extension needs Python's stable interface (Development.SABIModule), and this "
                        "Python (${Python_EXECUTABLE}) does not offer it")
  endif()
  set(_marble_python_interface STABLE_ABI)
endif()
if(MARBLE_DEBUG_FILE)   # nanobind strips at the link, which would leave no debug data to take out
  set(_marble_strip NOSTRIP)
endif()
nanobind_add_module(_native ${_marble_python_interface} ${_marble_strip} NB_STATIC NB_SUPPRESS_WARNINGS
  Convert.cpp
  MathContext.cpp
  MathExactExpressions.cpp
  MathFormula.cpp
  MathNumbers.cpp
  MathPoly.cpp
  Module.cpp
  PyPoly.cpp
)
target_link_libraries(_native PRIVATE marble_compiler marble::math)
marble_cxx_target(_native EXCEPTIONS)
# The extension exports its entry point and nothing else. Every other symbol stays inside it: the compiler's own, and
# MLIR's and LLVM's where a wheel links them in. Another package in the same Python process can carry an LLVM of its
# own, and a symbol left open to the outside could be bound to the other copy.
if(APPLE)
  target_link_options(_native PRIVATE -Wl,-exported_symbol,_PyInit__native)
else()
  target_link_options(_native PRIVATE -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exported.map)
  set_property(TARGET _native APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/exported.map)
endif()
# The debug data leaves the extension for MARBLE_DEBUG_FILE (cmake/MarbleFlags.cmake), and the extension is then
# stripped as nanobind strips it. Both keep the identifier that pairs them: the UUID on macOS, the build ID on Linux.
if(MARBLE_DEBUG_FILE)
  file(MAKE_DIRECTORY "${MARBLE_DEBUG_FILE}")
  if(APPLE)
    # With link-time optimization the linker compiles the code itself, and deletes the object file that the debug data
    # is read from unless it is told where to keep it. Stripping ends the linker's signature, so the file is signed
    # again.
    # The linker computes the UUID from what it links, the paths of the object files the debug data is read from
    # among it: they are written from the source folder on (and their times as 0, tools/build_wheel.sh sets
    # ZERO_AR_DATE), so that the same sources in another folder link to the same UUID; dsymutil is told the folder.
    target_link_options(_native PRIVATE -Wl,-dead_strip -Wl,-object_path_lto,${CMAKE_CURRENT_BINARY_DIR}/_native.lto
                        -Wl,-oso_prefix,${CMAKE_SOURCE_DIR}/)
    add_custom_command(TARGET _native POST_BUILD VERBATIM
      COMMAND ${MARBLE_LLVM_PREFIX}/bin/dsymutil $<TARGET_FILE:_native> --oso-prepend-path=${CMAKE_SOURCE_DIR}
              -o ${MARBLE_DEBUG_FILE}/$<TARGET_FILE_NAME:_native>.dSYM
      # dsymutil's record of where the extension was linked, which reading the debug data does not need
      COMMAND ${CMAKE_COMMAND} -E rm -rf
              ${MARBLE_DEBUG_FILE}/$<TARGET_FILE_NAME:_native>.dSYM/Contents/Resources/Relocations
      COMMAND strip -S -x $<TARGET_FILE:_native>
      COMMAND codesign --force --sign - $<TARGET_FILE:_native>)
  else()
    target_link_options(_native PRIVATE -Wl,--build-id)   # a linker gives none unless it is asked
    add_custom_command(TARGET _native POST_BUILD VERBATIM
      COMMAND ${MARBLE_LLVM_PREFIX}/bin/llvm-objcopy --only-keep-debug $<TARGET_FILE:_native>
              ${MARBLE_DEBUG_FILE}/$<TARGET_FILE_NAME:_native>.debug
      COMMAND ${MARBLE_LLVM_PREFIX}/bin/llvm-strip --strip-all $<TARGET_FILE:_native>)
  endif()
endif()
# Keep the module's directory separate from the build files for the editable install.
set_target_properties(_native PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bindings")
if(NOT MARBLE_STATIC_MLIR)   # the shared libLLVM and libMLIR, where the extension loads them
  set_target_properties(_native PROPERTIES INSTALL_RPATH "${MARBLE_LLVM_PREFIX}/lib")
endif()

if(SKBUILD)
  install(TARGETS _native LIBRARY DESTINATION marble_quantum)
  # The built-in libraries (frontend/lib): an installed package finds them inside itself (expand/libraries.py).
  install(DIRECTORY "${CMAKE_SOURCE_DIR}/frontend/lib/" DESTINATION marble_quantum/lib FILES_MATCHING PATTERN "*.mb")
endif()
