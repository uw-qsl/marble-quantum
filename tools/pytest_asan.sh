#!/usr/bin/env bash
# tools/pytest_asan.sh: the cross-language tests against the `asan` tree's extension, built with AddressSanitizer and
# UndefinedBehaviorSanitizer.
#
# The sanitizer runtime must be in the process before Python starts. On macOS, a framework Python's bin/python3.x is a
# launcher that execs Python.app's binary and drops DYLD_INSERT_LIBRARIES on the way, so the script runs that binary
# directly, with the virtualenv's site-packages and the front end on PYTHONPATH (a PYTHONPATH entry does not run the
# editable install's .pth hook). LeakSanitizer is off here: CPython keeps its own allocations at exit, and leaks of the
# library are checked by the C++ tests under asan; nanobind still checks for leaked instances.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
source tools/lib.sh

configure asan
cmake --build --preset asan --target _native >build/check/pytest-asan-build.log 2>&1 \
  || fail "build (asan, _native)" build/check/pytest-asan-build.log
native="$(ls build/asan/bindings/_native*.so)"
site="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
python=.venv/bin/python
if [[ "$(uname)" == Darwin ]]; then
  runtime="$("$LLVM/bin/clang" -print-file-name=libclang_rt.asan_osx_dynamic.dylib)"
  framework="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX") or "")')"
  version="$(.venv/bin/python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  app="$framework/Python.framework/Versions/$version/Resources/Python.app/Contents/MacOS/Python"
  [[ -n "$framework" && -x "$app" ]] && python="$app"
  export DYLD_INSERT_LIBRARIES="$runtime"
else
  export LD_PRELOAD="$("$LLVM/bin/clang" -print-file-name=libclang_rt.asan-x86_64.so)"
fi
export ASAN_OPTIONS="detect_leaks=0:halt_on_error=1:detect_stack_use_after_return=1:allow_user_poisoning=0" # lib.sh
export PYTHONPATH="$site:$root/frontend"
MARBLE_NATIVE="$native" "$python" -m pytest -q -p no:cacheprovider tests "$@"
