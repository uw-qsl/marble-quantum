# The compilers of the LLVM 23 release that MLIR comes from.
#
# The LLVM prefix is MARBLE_LLVM_PREFIX (environment or cache), else Homebrew's `llvm` on macOS, else
# /usr/lib/llvm-23 (apt.llvm.org). The standard library is the one that LLVM and MLIR were built with: Homebrew's
# clang compiles against its libc++ headers and links the system libc++, as Homebrew's libMLIR does; Debian's
# packages use libstdc++, which is clang's default there.

if(NOT MARBLE_LLVM_PREFIX AND DEFINED ENV{MARBLE_LLVM_PREFIX})
  set(MARBLE_LLVM_PREFIX "$ENV{MARBLE_LLVM_PREFIX}")
endif()
if(NOT MARBLE_LLVM_PREFIX)
  if(CMAKE_HOST_APPLE)
    execute_process(COMMAND brew --prefix llvm OUTPUT_VARIABLE MARBLE_LLVM_PREFIX
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  else()
    set(MARBLE_LLVM_PREFIX "/usr/lib/llvm-23")
  endif()
endif()
if(NOT EXISTS "${MARBLE_LLVM_PREFIX}/bin/clang++")
  message(FATAL_ERROR "No LLVM 23 at '${MARBLE_LLVM_PREFIX}': set MARBLE_LLVM_PREFIX")
endif()
set(MARBLE_LLVM_PREFIX "${MARBLE_LLVM_PREFIX}" CACHE PATH "The LLVM 23 installation (clang, MLIR, FileCheck)")

set(CMAKE_C_COMPILER "${MARBLE_LLVM_PREFIX}/bin/clang")
set(CMAKE_CXX_COMPILER "${MARBLE_LLVM_PREFIX}/bin/clang++")
# MLIR from another prefix when MARBLE_MLIR_PREFIX is set: every preset but `release` takes MLIR built with assertions
# (tools/build_mlir.sh), found before the compilers' own.
set(MARBLE_MLIR_PREFIX "${MARBLE_MLIR_PREFIX}" CACHE PATH "An MLIR 23.1 installation to use instead of the compilers'")
if(MARBLE_MLIR_PREFIX)
  list(APPEND CMAKE_PREFIX_PATH "${MARBLE_MLIR_PREFIX}")
endif()
list(APPEND CMAKE_PREFIX_PATH "${MARBLE_LLVM_PREFIX}")
# On macOS, FLINT, GMP and MPFR from their own Homebrew prefixes, never Homebrew's shared include directory, which
# also holds other packages' headers (GoogleTest's, Abseil's) that would shadow the ones the build fetches.
if(CMAKE_HOST_APPLE)
  foreach(_marble_package flint gmp mpfr)
    execute_process(COMMAND brew --prefix ${_marble_package} OUTPUT_VARIABLE _marble_prefix
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_marble_prefix)
      list(APPEND CMAKE_PREFIX_PATH "${_marble_prefix}")
    endif()
  endforeach()
endif()
