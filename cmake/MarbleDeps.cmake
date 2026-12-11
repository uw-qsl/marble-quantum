# The dependencies of section 3.2: MLIR 23 (with LLVM), FLINT 3.3+ with GMP, ankerl::unordered_dense 4.x,
# GoogleTest and nanobind 3.1 from the Python environment. LLVM, MLIR, FLINT and nanobind headers are system headers,
# so our warnings apply only to our code.

include(FetchContent)

# A tree configured on another MLIR keeps that MLIR's directories in its cache: find MLIR again when they are not
# under the prefix this configuration names.
if(MARBLE_MLIR_PREFIX)
  set(_marble_mlir_prefix "${MARBLE_MLIR_PREFIX}")
else()
  set(_marble_mlir_prefix "${MARBLE_LLVM_PREFIX}")
endif()
cmake_path(IS_PREFIX _marble_mlir_prefix "${MLIR_DIR}" NORMALIZE _marble_mlir_cached)
if(MLIR_DIR AND NOT _marble_mlir_cached)
  unset(MLIR_DIR CACHE)
  unset(LLVM_DIR CACHE)
endif()
find_package(MLIR 23.1 REQUIRED CONFIG)
message(STATUS "MLIR ${LLVM_PACKAGE_VERSION} from ${MLIR_DIR}, assertions ${LLVM_ENABLE_ASSERTIONS}")
option(MARBLE_MLIR_ASSERTIONS "Require MLIR built with assertions (tools/build_mlir.sh)" OFF)
if(MARBLE_MLIR_ASSERTIONS AND NOT LLVM_ENABLE_ASSERTIONS)
  message(FATAL_ERROR "This preset needs MLIR built with assertions; ${MLIR_DIR} has none: run tools/build_mlir.sh")
endif()

# NDEBUG changes the layout of LLVM types such as llvm::Statistic (an empty class with it, about 40 bytes without),
# and MLIR constructs a pass's statistics in the library. Against an MLIR built with assertions our code must not
# define NDEBUG, or the library writes a whole statistic into the byte our code gave it (a heap
# overflow, which the fuzz build shows). The other way round, our code's statistic is the larger one and the library writes none
# of it, so a build against an MLIR without assertions keeps its build type's choice (a Debug build its asserts).
# Directory compile options reach every target below this point, after CMake's build-type flags.
if(LLVM_ENABLE_ASSERTIONS)
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-UNDEBUG>")
endif()

# The standard library checks what it can check cheaply (an index inside its container, an optional that holds a
# value), in every build: a fault stops the compilation where it is, and never reads past the data and goes on to a
# wrong circuit. libstdc++ takes its assertions and libc++ its fast mode; MLIR built with assertions asks for a
# stricter mode of libc++ (LLVM_DEFINITIONS), which every target then takes, so that one build has one mode.
string(REGEX MATCH "_LIBCPP_HARDENING_MODE=[A-Z_]+" _marble_libcxx_mode "${LLVM_DEFINITIONS}")
if(NOT _marble_libcxx_mode)
  set(_marble_libcxx_mode "_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_FAST")
endif()
add_compile_definitions(_GLIBCXX_ASSERTIONS ${_marble_libcxx_mode})

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
set(LLVM_RUNTIME_OUTPUT_INTDIR "${CMAKE_BINARY_DIR}/bin")
set(LLVM_LIBRARY_OUTPUT_INTDIR "${CMAKE_BINARY_DIR}/lib")
set(MLIR_BINARY_DIR "${CMAKE_BINARY_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)

# marble::mlir: MLIR and LLVM as the shared libraries the release ships (MLIR_LINK_MLIR_DYLIB), never mixed with
# their static components, whose command-line options would then be registered twice.
#
# A wheel carries no libLLVM and no libMLIR (together over 300 MB): MARBLE_STATIC_MLIR links the static components the
# compiler uses into the extension instead. It needs an MLIR built without the shared libraries (tools/build_mlir.sh
# --static), and it is for the extension: the compiler's tools and tests are built against the shared libraries.
option(MARBLE_STATIC_MLIR "Link MLIR and LLVM into the extension as static libraries (a wheel)" OFF)
add_library(marble_mlir INTERFACE)
add_library(marble::mlir ALIAS marble_mlir)
target_include_directories(marble_mlir SYSTEM INTERFACE ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
# LLVM_DEFINITIONS is one string of -D flags: split, as LLVM's own CMake guide does, or the first takes the others as
# its value (MLIR built with assertions starts it with _LIBCPP_HARDENING_MODE=...).
separate_arguments(_marble_llvm_definitions NATIVE_COMMAND "${LLVM_DEFINITIONS}")
target_compile_definitions(marble_mlir INTERFACE ${_marble_llvm_definitions})
if(MARBLE_STATIC_MLIR)
  if(LLVM_LINK_LLVM_DYLIB)
    message(FATAL_ERROR "MARBLE_STATIC_MLIR needs an MLIR built without the shared libLLVM, and ${MLIR_DIR} links it: "
                        "run tools/build_mlir.sh --static and set MARBLE_MLIR_PREFIX to its prefix")
  endif()
  set(MARBLE_LLVM_LIBRARY LLVMSupport)
  target_link_libraries(marble_mlir INTERFACE MLIRParser MLIRPass MLIRRewrite MLIRTransformUtils MLIRIR MLIRSupport
                                              LLVMSupport)
else()
  set(MARBLE_LLVM_LIBRARY LLVM)
  target_link_libraries(marble_mlir INTERFACE MLIR LLVM)
endif()

# FLINT, with GMP (FLINT's headers include gmp.h) and MPFR (correctly rounded conversion to double).
find_path(FLINT_INCLUDE_DIR flint/flint.h REQUIRED)
find_library(FLINT_LIBRARY flint REQUIRED)
find_path(GMP_INCLUDE_DIR gmp.h REQUIRED)
find_library(GMP_LIBRARY gmp REQUIRED)
find_path(MPFR_INCLUDE_DIR mpfr.h REQUIRED)
find_library(MPFR_LIBRARY mpfr REQUIRED)
file(STRINGS "${FLINT_INCLUDE_DIR}/flint/flint.h" _flint_version REGEX "^#define __FLINT_RELEASE ")
string(REGEX MATCH "[0-9]+" _flint_release "${_flint_version}")
if(_flint_release LESS 30300)
  message(FATAL_ERROR "FLINT 3.3 or later is required (found release ${_flint_release})")
endif()
message(STATUS "FLINT release ${_flint_release} from ${FLINT_LIBRARY}")
add_library(marble_flint INTERFACE)
add_library(marble::flint ALIAS marble_flint)
target_include_directories(marble_flint SYSTEM INTERFACE "${FLINT_INCLUDE_DIR}" "${GMP_INCLUDE_DIR}" "${MPFR_INCLUDE_DIR}")
target_link_libraries(marble_flint INTERFACE "${FLINT_LIBRARY}" "${MPFR_LIBRARY}" "${GMP_LIBRARY}")

FetchContent_Declare(unordered_dense
  URL https://github.com/martinus/unordered_dense/archive/refs/tags/v4.11.0.tar.gz
  URL_HASH SHA256=a232f7433b45872d43e4dc74a25cbd58effc0be76e3d704b34e5de3c637eed77
  DOWNLOAD_EXTRACT_TIMESTAMP ON SYSTEM)
FetchContent_MakeAvailable(unordered_dense)

if(NOT MARBLE_FUZZ AND NOT SKBUILD)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
    URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
    DOWNLOAD_EXTRACT_TIMESTAMP ON SYSTEM)
  FetchContent_MakeAvailable(googletest)
  # Built as our tests are, so that GTEST_HAS_EXCEPTIONS and GTEST_HAS_RTTI agree between library and tests.
  target_compile_options(gtest PRIVATE -fno-exceptions -fno-rtti -w)
  target_compile_options(gtest_main PRIVATE -fno-exceptions -fno-rtti -w)
endif()

if(NOT MARBLE_FUZZ)
  find_package(Python 3.12 COMPONENTS Interpreter REQUIRED)            # lit, and the bindings' tests
endif()
if(MARBLE_BUILD_BINDINGS AND NOT MARBLE_FUZZ)
  # A wheel's extension is built for Python's stable interface (bindings/CMakeLists.txt): scikit-build-core names the
  # component that needs (Development.SABIModule); without it nanobind builds for the one interpreter, silently.
  find_package(Python 3.12 COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT} REQUIRED)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                  OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  find_package(nanobind 3.1 CONFIG REQUIRED)
  # nanobind's sources are compiled from where the build installed the package, a new temporary folder each build
  # (MARBLE_NO_MACHINE_PATHS, cmake/MarbleFlags.cmake).
  if(MARBLE_NO_MACHINE_PATHS)
    get_filename_component(_marble_nanobind "${nanobind_ROOT}" DIRECTORY)
    add_compile_options(-ffile-prefix-map=${_marble_nanobind}=nanobind)
  endif()
endif()
