# cmake -P cmake/print-llvm-prefix.cmake: prints the LLVM 23 prefix that cmake/toolchain.cmake chooses.
include("${CMAKE_CURRENT_LIST_DIR}/toolchain.cmake")
message(NOTICE "${MARBLE_LLVM_PREFIX}")
