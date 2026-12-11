#!/usr/bin/env bash
# GMP, MPFR and FLINT for a macOS wheel, built from source for the wheel's oldest macOS (MACOSX_DEPLOYMENT_TARGET):
#
#   MACOSX_DEPLOYMENT_TARGET=14.0 tools/wheel/macos_libraries.sh [PREFIX]   # default ../toolchain/wheel-libraries
#
# Homebrew's copies are built for the macOS of the machine they are installed on, and a wheel that carries them runs
# on that macOS and later only. Each source is checked against its SHA-256 (the same as tools/wheel/manylinux.Dockerfile).
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
prefix="${1:-$root/../toolchain/wheel-libraries}"
: "${MACOSX_DEPLOYMENT_TARGET:?set MACOSX_DEPLOYMENT_TARGET, the oldest macOS the wheel runs on}"
export MACOSX_DEPLOYMENT_TARGET
jobs="${JOBS:-6}"
host="$(uname -m | sed 's/arm64/aarch64/')-apple-darwin"   # a host with no CPU model: any machine of the architecture
work="$(dirname "$prefix")/src"
mkdir -p "$work" "$prefix"

fetched() {   # fetched NAME URL SHA256: the checked tarball's path
  local file="$work/$1"
  [[ -f "$file" ]] || curl -fsSL -o "$file" "$2"
  echo "$3  $file" | shasum -a 256 -c - >&2
  echo "$file"
}

gmp="$(fetched gmp-6.3.0.tar.xz https://ftpmirror.gnu.org/gmp/gmp-6.3.0.tar.xz \
  a3c2b80201b89e68616f4ad30bc66aee4927c3ce50e33929ca819d5c43538898)"
mpfr="$(fetched mpfr-4.2.2.tar.xz https://ftpmirror.gnu.org/mpfr/mpfr-4.2.2.tar.xz \
  b67ba0383ef7e8a8563734e2e889ef5ec3c3b898a01d00fa0a6869ad81c6ce01)"
flint="$(fetched flint-3.6.0.tar.gz https://github.com/flintlib/flint/releases/download/v3.6.0/flint-3.6.0.tar.gz \
  b95e2c7792f5eea4a1c8d2d42c4098434756832e57a094b295eb5dfdc9b4c36b)"

build="$(mktemp -d "$work/build.XXXXXX")"
trap 'rm -rf "$build"' EXIT
tar -C "$build" -xf "$gmp" && tar -C "$build" -xf "$mpfr" && tar -C "$build" -xf "$flint"
(cd "$build/gmp-6.3.0" && ./configure --build="$host" --host="$host" --prefix="$prefix" --disable-static \
   && make -j"$jobs" && make install) > "$work/gmp.log" 2>&1
(cd "$build/mpfr-4.2.2" && ./configure --build="$host" --host="$host" --prefix="$prefix" --with-gmp="$prefix" \
   --disable-static && make -j"$jobs" && make install) > "$work/mpfr.log" 2>&1
(cd "$build/flint-3.6.0" && ./configure --build="$host" --host="$host" --prefix="$prefix" --with-gmp="$prefix" \
   --with-mpfr="$prefix" --disable-static && make -j"$jobs" && make install) > "$work/flint.log" 2>&1
echo "$MACOSX_DEPLOYMENT_TARGET" > "$prefix/macos-target"
echo "macos_libraries: GMP 6.3.0, MPFR 4.2.2 and FLINT 3.6.0 for macOS $MACOSX_DEPLOYMENT_TARGET in $prefix"
