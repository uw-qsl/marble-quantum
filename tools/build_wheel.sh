#!/usr/bin/env bash
# One wheel of marble-quantum for this machine that needs nothing else installed, in dist/:
#
#   tools/build_wheel.sh
#
# 1. the extension, with MLIR and LLVM linked in (MARBLE_STATIC_MLIR; the static MLIR is built first when it is
#    missing: tools/build_mlir.sh --static) and built for Python's stable interface, so the one wheel serves Python
#    3.12 and later;
# 2. FLINT, GMP and MPFR copied into the wheel as shared libraries (auditwheel on Linux, delocate on macOS);
# 3. the wheel installed alone in a new environment, where tools/wheel_check.py must pass.
#
# The wheel is optimized as a release is, whatever time the build takes (it is built once a release):
# - MARBLE_LTO=full (the default), thin or off: MARBLE's own code is optimized as a whole when it is linked.
# - MARBLE_PGO=1 (the default) or 0: the optimizer is guided by a profile. The wheel is then built twice. The first
#   build is instrumented; installed alone, it compiles the comparison's quick set once (tools/wheel/train.py) and
#   writes what it executed. The second build is the wheel, optimized for that. The profile is kept beside the wheel
#   (dist/<the wheel's name>.profdata): a profile's counts differ from one training run to the next (a hash table keyed
#   by addresses probes differently), so the same wheel is rebuilt from the same sources with that profile,
#   MARBLE_PROFILE=<file>, which skips the first build.
#
# What the wheel does not carry:
# - Its debug data. The extension is built with its line tables, and they are taken out of it into
#   dist/<the wheel's name>.debug.tar.gz, kept with the release: an address in a crash report is read back to its source
#   line with it (llvm-symbolizer --obj=<the file inside>).
# - A path of this machine: the compiler writes every path from the source folder on. And the wheel's files carry the
#   commit's time (SOURCE_DATE_EPOCH, where it is set, instead), not the build's.
# tools/wheel/debug_check.py checks both on the finished wheel.
#
# Needs what tools/setup.sh needs, and auditwheel (Linux; with patchelf) or delocate (macOS) in the Python it runs:
# PYTHON, else .venv/bin/python. MARBLE_STATIC_MLIR_PREFIX names another static MLIR. Link-time optimization links with
# lld on Linux, and the profile needs clang's profile runtime and llvm-profdata, all of the same LLVM as the compiler.
# Nothing is uploaded anywhere.
#
# On macOS the wheel is for MACOSX_DEPLOYMENT_TARGET and every later macOS (default 14.0: MARBLE needs macOS 13.3,
# for the C++ library's to_chars of a floating-point number, and pip tells macOS versions apart by their first number).
# The static MLIR and the three libraries the wheel carries are built for the same macOS, the libraries from source
# (tools/wheel/macos_libraries.sh; Homebrew's are built for the machine's own macOS).
#
# A wheel for every Linux is built in a container instead: tools/wheel/manylinux.Dockerfile runs this script there.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
python="${PYTHON:-$root/.venv/bin/python}"
mlir="${MARBLE_STATIC_MLIR_PREFIX:-$root/../toolchain/mlir-23.1.2-static}"
if [[ "$(uname -s)" == Darwin ]]; then
  export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
  libraries="${MARBLE_WHEEL_LIBRARIES:-$root/../toolchain/wheel-libraries}"
  [[ -f "$libraries/lib/libflint.dylib" ]] || tools/wheel/macos_libraries.sh "$libraries"
fi
[[ -f "$mlir/lib/cmake/mlir/MLIRConfig.cmake" ]] || tools/build_mlir.sh --static "$mlir"

llvm="${MARBLE_LLVM_PREFIX:-$(brew --prefix llvm 2>/dev/null || echo /usr/lib/llvm-23)}"
lto="${MARBLE_LTO:-full}"
pgo="${MARBLE_PGO:-1}"
case "$lto" in 1) lto=thin ;; 0) lto=off ;; esac   # as tools/setup.sh spells its switch
case "$lto" in full|thin|off) ;; *) echo "build_wheel: MARBLE_LTO is full, thin or off, not '$lto'" >&2; exit 1 ;; esac
case "$pgo" in 1|0) ;; *) echo "build_wheel: MARBLE_PGO is 1 or 0, not '$pgo'" >&2; exit 1 ;; esac

work="$root/build/wheel"
define="MARBLE_STATIC_MLIR=ON;MARBLE_MLIR_PREFIX=$mlir;MARBLE_LTO=$(echo "$lto" | tr a-z A-Z)"
define="$define;MARBLE_NO_MACHINE_PATHS=ON;MARBLE_DEBUG_FILE=$work/debug"
if [[ -z "${SOURCE_DATE_EPOCH:-}" ]]; then
  SOURCE_DATE_EPOCH="$(git -C "$root" log -1 --format=%ct 2>/dev/null || true)"
fi
if [[ -n "$SOURCE_DATE_EPOCH" ]]; then export SOURCE_DATE_EPOCH; else unset SOURCE_DATE_EPOCH; fi
if [[ "$(uname -s)" == Darwin ]]; then
  for built in "$libraries" "$mlir"; do   # each records the macOS it was built for
    if [[ "$(cat "$built/macos-target" 2>/dev/null)" != "$MACOSX_DEPLOYMENT_TARGET" ]]; then
      echo "build_wheel: $built is not built for macOS $MACOSX_DEPLOYMENT_TARGET: build it again for that macOS" >&2
      exit 1
    fi
  done
  define="$define;CMAKE_PREFIX_PATH=$libraries;CMAKE_OSX_DEPLOYMENT_TARGET=$MACOSX_DEPLOYMENT_TARGET"
  export ZERO_AR_DATE=1   # archives and the linker's debug map record no file times
fi
raw="$work/raw"
given="${MARBLE_PROFILE:-}"
if [[ -n "$given" ]]; then   # read before the folder it may lie in is cleared
  [[ -f "$given" ]] || { echo "build_wheel: MARBLE_PROFILE names no file: $given" >&2; exit 1; }
  kept="$(mktemp)"
  cp "$given" "$kept"
fi
rm -rf "$work"
mkdir -p "$raw" "$root/dist"
if [[ -n "$given" ]]; then
  mv "$kept" "$work/marble.profdata"
  define="$define;MARBLE_PROFILE_USE=$work/marble.profdata"
elif [[ "$pgo" == 1 ]]; then
  # The instrumented build, with every other option of the wheel's: its profile is of the code the wheel compiles.
  profiles="$work/profiles"
  SKBUILD_BUILD_DIR="$work/instrumented-build" SKBUILD_CMAKE_DEFINE="$define;MARBLE_PROFILE_GENERATE=$profiles" \
    "$python" -m pip wheel . --no-deps -w "$work/instrumented"
  "$python" -m venv "$work/train"
  "$work/train/bin/python" -m pip install --quiet "$work"/instrumented/marble_quantum-*.whl
  (cd "$work/train" && bin/python "$root/tools/wheel/train.py")
  "$llvm/bin/llvm-profdata" merge -o "$work/marble.profdata" "$profiles"
  define="$define;MARBLE_PROFILE_USE=$work/marble.profdata"
fi
SKBUILD_CMAKE_DEFINE="$define" "$python" -m pip wheel . --no-deps -w "$raw"

repaired="$work/repaired"
case "$(uname -s)" in
  Linux)   # the command where the machine has one (the manylinux images), else the module in this Python
    if command -v auditwheel >/dev/null; then repair=(auditwheel); else repair=("$python" -m auditwheel); fi
    "${repair[@]}" repair "$raw"/marble_quantum-*.whl -w "$repaired" ;;
  Darwin) "$python" -m delocate.cmd.delocate_wheel -w "$repaired" "$raw"/marble_quantum-*.whl ;;
  *) echo "build_wheel: no wheel is built on $(uname -s)" >&2; exit 1 ;;
esac
wheel="$(ls "$repaired"/marble_quantum-*.whl)"

check="$work/check"
"$python" -m venv "$check"
"$check/bin/python" -m pip install --quiet "$wheel"
(cd "$check" && bin/python "$root/tools/wheel_check.py")
"$python" "$root/tools/wheel/debug_check.py" "$wheel" "$work/debug" "$llvm" "$root"

cp "$wheel" "$root/dist/"
[[ -f "$work/marble.profdata" ]] && cp "$work/marble.profdata" "$root/dist/$(basename "$wheel" .whl).profdata"
# The debug data's archive, the same bytes for the same build: its members sorted, each with the commit's time and no
# owner, and gzip's own header without a time.
"$python" - "$work/debug" "$root/dist/$(basename "$wheel" .whl).debug.tar.gz" <<'ARCHIVE'
import gzip, io, os, sys, tarfile
from pathlib import Path
folder, out = Path(sys.argv[1]), sys.argv[2]
when = int(os.environ.get('SOURCE_DATE_EPOCH', '0'))
data = io.BytesIO()
with tarfile.open(fileobj=data, mode='w', format=tarfile.PAX_FORMAT) as archive:
    for path in sorted(folder.rglob('*')):
        info = archive.gettarinfo(path, str(path.relative_to(folder)))
        info.mtime, info.uid, info.gid, info.uname, info.gname = when, 0, 0, '', ''
        info.mode = 0o755 if path.is_dir() or os.access(path, os.X_OK) else 0o644
        with open(path, 'rb') if path.is_file() else io.BytesIO() as body:
            archive.addfile(info, body if path.is_file() else None)
with open(out, 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0, filename='') as packed:
    packed.write(data.getvalue())
ARCHIVE
ls -l "$root/dist/$(basename "$wheel" .whl)".*
