#!/usr/bin/env bash
# The one setup command: from a clean clone, `tools/setup.sh`, then `tools/check.sh`.
#
# Needs, installed beforehand: LLVM 23 with MLIR (Homebrew `llvm` on macOS; apt.llvm.org's
# clang-23, libmlir-23-dev, mlir-23-tools and llvm-23-tools on Linux), CMake 3.30+, Ninja, ccache, FLINT 3.3+ with GMP
# and MPFR, and Python 3.12+. On macOS: brew install llvm cmake ninja ccache flint python@3.14.
# It builds MLIR 23.1.2 with assertions for the dev and asan presets when it is missing (tools/build_mlir.sh, about 45
# minutes, in ../toolchain), creates .venv, installs requirements.txt into it, builds the release preset, and
# installs `marble` editable against that build. MARBLE_LTO=1 enables ThinLTO, which release builds use
# and the paper's measurements use.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

python="${PYTHON:-}"
if [[ -z "$python" ]]; then
  for candidate in python3.14 python3.13 python3.12 python3; do
    if command -v "$candidate" >/dev/null; then python="$candidate"; break; fi
  done
fi
"$python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else "Python 3.12 or later is required")'
for tool in cmake ninja ccache; do
  command -v "$tool" >/dev/null || { echo "setup: $tool is not installed" >&2; exit 1; }
done

[[ -f ../toolchain/mlir-23.1.2-assert/lib/cmake/mlir/MLIRConfig.cmake ]] || tools/build_mlir.sh
[[ -x .venv/bin/python ]] || "$python" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt
lto=OFF
linker=DEFAULT
if [[ "${MARBLE_LTO:-0}" == 1 ]]; then
  lto=ON
  # On Linux clang's ThinLTO links with lld; on macOS the system linker reads it through the LLVM's own libLTO.
  [[ "$(uname -s)" == Linux ]] && linker=LLD
fi
cmake --preset release -DCMAKE_INTERPROCEDURAL_OPTIMIZATION="$lto" -DCMAKE_LINKER_TYPE="$linker"
ninja -C build/release -j "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
.venv/bin/python -m pip install --quiet --no-build-isolation -e .
.venv/bin/python -c 'import marble_quantum._native as n
print("marble_quantum._native:", n.math.version(), "|", n.compiler.version())'
echo "setup: done. Run tools/check.sh."
