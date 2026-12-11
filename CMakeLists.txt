cmake_minimum_required(VERSION 3.30)

# Clang and MLIR from one LLVM 23 release, unless a toolchain was given (cmake/toolchain.cmake).
if(NOT CMAKE_TOOLCHAIN_FILE)
  set(CMAKE_TOOLCHAIN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/cmake/toolchain.cmake")
endif()

project(marble VERSION 0.1.0 LANGUAGES C CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(MarbleFlags)
include(MarbleDeps)

set(MARBLE_VERSION "${PROJECT_VERSION}")

add_subdirectory(math)
add_subdirectory(compiler)
if(MARBLE_BUILD_BINDINGS AND NOT MARBLE_FUZZ)
  add_subdirectory(bindings bindings-build)
endif()
if(MARBLE_FUZZ)
  add_subdirectory(fuzz)
endif()
