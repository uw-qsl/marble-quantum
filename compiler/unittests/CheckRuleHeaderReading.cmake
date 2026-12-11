# Runs HeaderRulesTest.cpp's EveryRegisteredHeaderIsRead (cmake -DTESTS=marble_compile_tests -P this) and
# fails unless that one test ran exactly once and passed, and nothing was skipped: a filter that selects no test, a
# skip, or a run repeated from the environment would otherwise pass. The flags set here override the environment's.
execute_process(COMMAND "${TESTS}" --gtest_filter=HeaderRules.EveryRegisteredHeaderIsRead --gtest_repeat=1
                        --gtest_brief=0
                RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE output)
string(REGEX MATCHALL "[[] RUN      []] HeaderRules[.]EveryRegisteredHeaderIsRead" runs "${output}")
string(REGEX MATCHALL "[[]       OK []] HeaderRules[.]EveryRegisteredHeaderIsRead" passes "${output}")
list(LENGTH runs run_count)
list(LENGTH passes pass_count)
string(FIND "${output}" "[  SKIPPED ]" skipped)
if(NOT status EQUAL 0 OR NOT run_count EQUAL 1 OR NOT pass_count EQUAL 1 OR NOT skipped EQUAL -1)
  message(FATAL_ERROR "${output}")
endif()
