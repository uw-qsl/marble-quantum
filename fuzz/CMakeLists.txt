# libFuzzer targets (the `fuzz` preset): tools/fuzz.sh runs each for a fixed number of executions.
foreach(target fuzz_math_reader fuzz_attr_parser fuzz_compile)
  add_executable(${target} ${target}.cpp)
  target_link_options(${target} PRIVATE -fsanitize=fuzzer)
  marble_cxx_target(${target})
endforeach()
target_link_libraries(fuzz_math_reader PRIVATE marble::math)
target_link_libraries(fuzz_attr_parser PRIVATE marble_dialect)
target_link_libraries(fuzz_compile PRIVATE marble_compiler)
