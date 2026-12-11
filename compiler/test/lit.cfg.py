# lit configuration for the compiler's tests: marble-opt, with FileCheck, not and count from LLVM 23.
import os
import shlex
import sys

import lit.formats

config.name = "MARBLE"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir", ".test"]  # .test: the language server's JSON-RPC inputs, as MLIR's own are
config.excludes = ["lit.cfg.py", "lit.site.cfg.py", "CMakeLists.txt"]
config.test_source_root = os.path.dirname(__file__)
# MARBLE_LIT_EXEC_ROOT: a run's own outputs (%t), where runs of one tree go at once (tools/fault_check.sh:
# parallel runs must not share their %t files).
config.test_exec_root = os.environ.get("MARBLE_LIT_EXEC_ROOT", os.path.join(config.marble_tools_dir, "test"))

path = os.pathsep.join([config.marble_tools_dir, config.llvm_tools_dir, config.environment.get("PATH", "")])
config.environment["PATH"] = path
config.substitutions.extend([
    ("%{python}", shlex.quote(sys.executable)),
    ("%{compile_commands}", shlex.quote(config.marble_compile_commands)),
    ("%{cmake}", shlex.quote(config.cmake_command)),
])
# The faults' switches too (tools/fault_check.sh): lit passes no variable it is not told of.
for name in ("ASAN_OPTIONS", "UBSAN_OPTIONS", "LSAN_OPTIONS", "MARBLE_MATH_FAULT", "MARBLE_COMPILER_FAULT"):
    if name in os.environ:
        config.environment[name] = os.environ[name]

if config.marble_faults:
    config.available_features.add("faults")  # the faults preset: MARBLE_COMPILER_FAULT=<name> turns a fault on
if config.marble_asan_selftest:
    config.available_features.add("asan-selftest")
if config.marble_asserts:
    config.available_features.add("asserts")
