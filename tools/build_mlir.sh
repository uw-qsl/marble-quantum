#!/usr/bin/env bash
# MLIR 23.1.2 built from source, in one of two forms:
#
#   tools/build_mlir.sh [PREFIX]            # default: ../toolchain/mlir-23.1.2-assert, beside this repository
#   tools/build_mlir.sh --static [PREFIX]   # default: ../toolchain/mlir-23.1.2-static
#
# The first is MLIR with LLVM's assertions on, for the `dev`, `asan`, `faults` and `fuzz` presets (passes that mutate
# IR are checked against MLIR's own invariants). `release` stays on Homebrew's MLIR, built without assertions. It is
# built as Homebrew's (shared libLLVM and libMLIR, the host target only). About 45 minutes on 6 cores, 2.7 GB installed.
#
# The second is what a wheel links in (MARBLE_STATIC_MLIR, tools/build_wheel.sh): static libraries only, no shared
# libLLVM or libMLIR, no assertions. On macOS it is built for MACOSX_DEPLOYMENT_TARGET where that is set.
#
# The release tarball is checked against its SHA-256. Both are built with the compilers the presets use, so the C++
# standard library matches.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
kind=assert
if [[ "${1:-}" == --static ]]; then kind=static; shift; fi
prefix="${1:-$root/../toolchain/mlir-23.1.2-$kind}"
work="$(dirname "$prefix")"
version=23.1.2
sha256=c98bbef08a2b4c2613cd50e9aa9ae7b69b1fe6c16b2c40373bc0ab6116fdf78a
llvm="$(brew --prefix llvm 2>/dev/null || echo /usr/lib/llvm-23)"

mkdir -p "$work/src"
tarball="$work/src/llvm-project-$version.src.tar.xz"
[[ -f "$tarball" ]] || curl -sSL -o "$tarball" \
  "https://github.com/llvm/llvm-project/releases/download/llvmorg-$version/llvm-project-$version.src.tar.xz"
# sha256sum is on every Linux; shasum is macOS's, and on Linux comes only with the full perl package
if command -v sha256sum >/dev/null; then
  echo "$sha256  $tarball" | sha256sum -c -
else
  echo "$sha256  $tarball" | shasum -a 256 -c -
fi
src="$work/src/llvm-project-$version.src"
[[ -d "$src/mlir" ]] || tar -C "$work/src" -xf "$tarball" "llvm-project-$version.src/"{llvm,mlir,cmake,third-party,libc}

if [[ $kind == static ]]; then
  build="$work/build-mlir-$version-static"
  form=(-DLLVM_ENABLE_ASSERTIONS=OFF -DLLVM_BUILD_LLVM_DYLIB=OFF -DLLVM_LINK_LLVM_DYLIB=OFF -DMLIR_LINK_MLIR_DYLIB=OFF
        -DBUILD_SHARED_LIBS=OFF)
else
  build="$work/build-mlir-$version"
  form=(-DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_BUILD_LLVM_DYLIB=ON -DLLVM_LINK_LLVM_DYLIB=ON -DMLIR_LINK_MLIR_DYLIB=ON)
fi
cmake -G Ninja -S "$src/llvm" -B "$build" \
  -DCMAKE_BUILD_TYPE=Release "${form[@]}" \
  -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_TARGETS_TO_BUILD=host -DLLVM_INSTALL_UTILS=ON \
  -DCMAKE_C_COMPILER="$llvm/bin/clang" -DCMAKE_CXX_COMPILER="$llvm/bin/clang++" \
  -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DMLIR_INCLUDE_TESTS=OFF \
  -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_ZLIB=OFF
cmake --build "$build" -j "${JOBS:-6}"
cmake --install "$build"
# The macOS it is built for (MACOSX_DEPLOYMENT_TARGET, else the machine's own), which a wheel's build checks.
[[ "$(uname -s)" == Darwin ]] && echo "${MACOSX_DEPLOYMENT_TARGET:-$(sw_vers -productVersion)}" > "$prefix/macos-target"
echo "build_mlir: MLIR $version ($kind) in $prefix"
