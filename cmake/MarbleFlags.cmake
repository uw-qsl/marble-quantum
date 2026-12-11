# Language mode, warnings, sanitizers and build switches of MARBLE's own targets.

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)               # no named modules
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)        # the static libraries also link into the Python extension

option(MARBLE_FAULTS "Compile in the fault points of section 5.4 (MARBLE_MATH_FAULT=<name> turns one on)" OFF)
option(MARBLE_ASAN_SELFTEST "Build the test-only use-after-erase pass that proves ASan can fail (section 3.6)" OFF)
option(MARBLE_FUZZ "Build only the libraries and the libFuzzer targets, instrumented for libFuzzer" OFF)
option(MARBLE_BUILD_BINDINGS "Build the Python extension marble_quantum._native" ON)
option(MARBLE_MEASURE "Count each run of MARBLE's own code with clang's counters (marble/math/Measure.h)" OFF)
option(MARBLE_MEASURE_SELFTEST "Build the test-only loop no step charges, proving a growth test can fail (Measure.h)" OFF)
set(MARBLE_SANITIZE "" CACHE STRING "Sanitizers for every target, as a list: address;undefined")
set(MARBLE_SANITIZER_DEFAULTS ${PROJECT_SOURCE_DIR}/math/lib/SanitizerDefaults.cpp) # marble_cxx_target

# -Wno-missing-designated-field-initializers: designated initializers name only the fields that differ from their
# default member initializers, the idiom of TotW #172 .
set(MARBLE_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wimplicit-fallthrough -Wswitch-enum -Werror
                    -Wno-missing-designated-field-initializers)

# Floating-point arithmetic is done as written: a multiplication and an addition are never fused into one operation.
# Clang fuses them where the machine has the instruction (arm64) and not where its baseline has none (x86-64), so a
# double could differ in its last digit between two platforms.
add_compile_options(-ffp-contract=off)

# How a release's wheel is optimized (tools/build_wheel.sh sets these; a checkout's own builds leave them off).
# MARBLE_LTO: the optimizer sees MARBLE's own code as a whole at link time, THIN (in parallel, each file importing what
# it calls) or FULL (as one module). MARBLE_PROFILE_GENERATE builds the code instrumented: every run writes what it
# executed into that folder. MARBLE_PROFILE_USE optimizes with the profile those runs give, merged by llvm-profdata.
set(MARBLE_LTO "OFF" CACHE STRING "Link-time optimization of MARBLE's own code: OFF, THIN or FULL")
set_property(CACHE MARBLE_LTO PROPERTY STRINGS OFF THIN FULL)
set(MARBLE_PROFILE_GENERATE "" CACHE PATH "Build instrumented: each run writes its profile into this folder")
set(MARBLE_PROFILE_USE "" CACHE FILEPATH "Optimize with this profile of an instrumented build's runs")
if(NOT MARBLE_LTO MATCHES "^(OFF|THIN|FULL)$")
  message(FATAL_ERROR "MARBLE_LTO is OFF, THIN or FULL, not '${MARBLE_LTO}'")
endif()
if(NOT MARBLE_LTO STREQUAL "OFF")
  if(MARBLE_LTO STREQUAL "FULL")   # CMake's own switch asks clang for -flto=thin
    foreach(_marble_language C CXX)
      set(CMAKE_${_marble_language}_COMPILE_OPTIONS_IPO -flto=full)
      set(CMAKE_${_marble_language}_LINK_OPTIONS_IPO -flto=full)
    endforeach()
  endif()
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
  if(NOT APPLE)   # on Linux clang's link-time optimization links with lld; macOS's linker reads it through libLTO
    set(CMAKE_LINKER_TYPE LLD)
  endif()
endif()
if(MARBLE_PROFILE_GENERATE AND MARBLE_PROFILE_USE)
  message(FATAL_ERROR "MARBLE_PROFILE_GENERATE and MARBLE_PROFILE_USE are two builds: the first makes the profile "
                      "of the second")
endif()
if(MARBLE_PROFILE_GENERATE)
  add_compile_options(-fprofile-generate=${MARBLE_PROFILE_GENERATE})
  add_link_options(-fprofile-generate=${MARBLE_PROFILE_GENERATE})
endif()
if(MARBLE_PROFILE_USE)
  if(NOT EXISTS "${MARBLE_PROFILE_USE}")
    message(FATAL_ERROR "MARBLE_PROFILE_USE names no file: ${MARBLE_PROFILE_USE}")
  endif()
  # A function whose code differs from the profiled one is compiled without its counts, and clang says so in a
  # warning, which stays a warning: an inline function of a library can have two forms under one name (unordered_dense's
  # error path throws where exceptions are on, in the bindings, and aborts elsewhere), and only one was profiled.
  add_compile_options(-fprofile-use=${MARBLE_PROFILE_USE} -Wno-error=backend-plugin)
endif()

# What else a wheel's build sets (tools/build_wheel.sh).
# MARBLE_DEBUG_FILE: a folder that takes the extension's debug data. The code is compiled with its line tables, which
# change no instruction; bindings/CMakeLists.txt takes them out of the extension once it is linked, so the wheel ships
# without them and an address in a crash report is still read back to its source line.
# MARBLE_NO_MACHINE_PATHS: nothing compiled records where it was built. A path under the source folder is written from
# that folder on, and one under another folder the build reads (the MLIR it links, a library's headers, the build's own
# Python packages) by that folder's role. Without it an error's location and a lambda's name carry the build machine's
# folders into the extension. For a wheel only: a checkout's own builds keep the paths their debuggers and coverage
# tools open.
set(MARBLE_DEBUG_FILE "" CACHE PATH "A folder that takes the extension's debug data out of the extension")
option(MARBLE_NO_MACHINE_PATHS "Write no path of the build machine into what is compiled" OFF)
if(MARBLE_DEBUG_FILE)
  add_compile_options(-gline-tables-only)
endif()
if(MARBLE_NO_MACHINE_PATHS)
  add_compile_options(-ffile-prefix-map=${CMAKE_SOURCE_DIR}/= -fdebug-compilation-dir=.)
  # The headers of the LLVM and MLIR the build uses, and of the libraries it was pointed at, by their role; each folder
  # also as the path its links resolve to, which is what a package's configuration often hands on.
  set(_marble_roles "${MARBLE_LLVM_PREFIX}=llvm" "${MARBLE_MLIR_PREFIX}=mlir")
  foreach(_marble_prefix IN LISTS CMAKE_PREFIX_PATH)
    list(APPEND _marble_roles "${_marble_prefix}=libraries")
  endforeach()
  foreach(_marble_role IN LISTS _marble_roles)
    string(REGEX MATCH "^(.*)=([a-z]+)$" _ "${_marble_role}")
    if(CMAKE_MATCH_1)
      file(REAL_PATH "${CMAKE_MATCH_1}" _marble_real)
      add_compile_options(-ffile-prefix-map=${CMAKE_MATCH_1}=${CMAKE_MATCH_2}
                          -ffile-prefix-map=${_marble_real}=${CMAKE_MATCH_2})
    endif()
  endforeach()
endif()

if(MARBLE_SANITIZE)
  list(JOIN MARBLE_SANITIZE "," _marble_san)
  add_compile_options(-fsanitize=${_marble_san} -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=${_marble_san})
endif()
if(MARBLE_FUZZ)
  add_compile_options(-fsanitize=fuzzer-no-link,address -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address)
endif()
if(MARBLE_FAULTS)
  add_compile_definitions(MARBLE_FAULTS=1)
endif()
# The measure build: MARBLE's own code counted (marble_cxx_target). Its self-test exists only there.
if(MARBLE_MEASURE)
  add_compile_definitions(MARBLE_MEASURE=1)
endif()
if(MARBLE_MEASURE_SELFTEST)
  if(NOT MARBLE_MEASURE)
    message(FATAL_ERROR "MARBLE_MEASURE_SELFTEST tests the measure build: set MARBLE_MEASURE too")
  endif()
  add_compile_definitions(MARBLE_MEASURE_SELFTEST=1)
endif()

# marble_cxx_target(<target> [EXCEPTIONS] [HARNESS]): our warnings as errors and, unless EXCEPTIONS is given, the LLVM
# configuration -fno-exceptions -fno-rtti. Only the bindings pass EXCEPTIONS (nanobind needs both). In the measure
# build every target's code is counted but a HARNESS's: a test's, a bench's or a test helper's own code (its inputs
# built, its checks) is not the compiler's work. -fcoverage-mapping lets llvm-cov name the lines a count came from
# (tools/measure_lines.py); it changes no count.
function(marble_cxx_target target)
  cmake_parse_arguments(ARG "EXCEPTIONS;HARNESS" "" "" ${ARGN})
  if(MARBLE_MEASURE AND NOT ARG_HARNESS)
    target_compile_options(${target} PRIVATE -fprofile-instr-generate -fcoverage-mapping)
    target_link_options(${target} PUBLIC -fprofile-instr-generate) # and in every binary that links it, the runtime
  endif()
  # A user's coroutine can contain over-aligned locals even when its promise has ordinary alignment.
  # Consumers of the traversal headers need the whole frame's alignment at the allocation call.
  target_compile_options(${target} PUBLIC -fcoro-aligned-allocation)
  target_compile_options(${target} PRIVATE ${MARBLE_WARNINGS})
  if(NOT ARG_EXCEPTIONS)
    target_compile_options(${target} PRIVATE -fno-exceptions -fno-rtti)
  endif()
  # Every executable starts from the sanitizer options the check runs with (empty but in an address-sanitized build).
  get_target_property(_type ${target} TYPE)
  if(_type STREQUAL "EXECUTABLE")
    target_sources(${target} PRIVATE ${MARBLE_SANITIZER_DEFAULTS})
  endif()
endfunction()
