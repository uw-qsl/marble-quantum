# A Linux wheel of marble-quantum, built where wheels for every Linux are built: manylinux_2_28 (glibc 2.28, so the
# wheel runs on any distribution from 2018 on). From the repository's root, for the machine's own architecture:
#
#   docker build --target out --output type=local,dest=dist --build-arg SOURCE_DATE_EPOCH=$(git log -1 --format=%ct) \
#     -f tools/wheel/manylinux.Dockerfile .
#
# The first stage is the toolchain, and changes only when a version below does: what the build needs and no
# distribution of that age has. GMP, MPFR and FLINT are built for any machine of the architecture (GMP picks its
# routines at run time; FLINT is configured for a host with no CPU model). LLVM 23.1.2 gives clang and MLIR, as static
# libraries only: the wheel's extension links MLIR in (MARBLE_STATIC_MLIR). It also gives what the wheel's optimization
# needs (tools/build_wheel.sh): lld, which links with link-time optimization, and clang's profile runtime with
# llvm-profdata, for the instrumented build and its profile. Each source is checked against its SHA-256.
# The second stage builds the wheel and checks it installed alone (tools/build_wheel.sh, tools/wheel_check.py).
ARG BASE=quay.io/pypa/manylinux_2_28_x86_64
FROM ${BASE} AS toolchain
ARG JOBS=8
ARG GMP=6.3.0
ARG GMP_SHA256=a3c2b80201b89e68616f4ad30bc66aee4927c3ce50e33929ca819d5c43538898
ARG MPFR=4.2.2
ARG MPFR_SHA256=b67ba0383ef7e8a8563734e2e889ef5ec3c3b898a01d00fa0a6869ad81c6ce01
ARG FLINT=3.6.0
ARG FLINT_SHA256=b95e2c7792f5eea4a1c8d2d42c4098434756832e57a094b295eb5dfdc9b4c36b
ARG LLVM=23.1.2
ARG LLVM_SHA256=c98bbef08a2b4c2613cd50e9aa9ae7b69b1fe6c16b2c40373bc0ab6116fdf78a
ENV PYTHON=/opt/python/cp312-cp312/bin/python
RUN $PYTHON -m pip install --no-cache-dir "cmake>=3.30,<4" ninja \
 && ln -sf /opt/python/cp312-cp312/bin/cmake /opt/python/cp312-cp312/bin/ninja /usr/local/bin/
WORKDIR /build
RUN curl -fsSL -o gmp.tar.xz https://ftpmirror.gnu.org/gmp/gmp-$GMP.tar.xz \
 && echo "$GMP_SHA256  gmp.tar.xz" | sha256sum -c - && tar -xf gmp.tar.xz \
 && (cd gmp-$GMP && ./configure --prefix=/usr/local --enable-fat --disable-static && make -j$JOBS && make install) \
 && rm -rf gmp*
RUN curl -fsSL -o mpfr.tar.xz https://ftpmirror.gnu.org/mpfr/mpfr-$MPFR.tar.xz \
 && echo "$MPFR_SHA256  mpfr.tar.xz" | sha256sum -c - && tar -xf mpfr.tar.xz \
 && (cd mpfr-$MPFR && ./configure --prefix=/usr/local --with-gmp=/usr/local --disable-static && make -j$JOBS \
     && make install) \
 && rm -rf mpfr*
RUN curl -fsSL -o flint.tar.gz https://github.com/flintlib/flint/releases/download/v$FLINT/flint-$FLINT.tar.gz \
 && echo "$FLINT_SHA256  flint.tar.gz" | sha256sum -c - && tar -xzf flint.tar.gz \
 && host="$(uname -m)-pc-linux-gnu" \
 && (cd flint-$FLINT && ./configure --build=$host --host=$host --prefix=/usr/local --with-gmp=/usr/local \
       --with-mpfr=/usr/local --disable-static && make -j$JOBS && make install) \
 && rm -rf flint* && ldconfig
# LLVM's build folder is a build cache, not a layer: a build that is cut short (a full disk, a stopped Docker) goes on
# from where it stopped when it is run again.
RUN --mount=type=cache,target=/build/llvm-build \
    curl -fsSL -o llvm.tar.xz \
      https://github.com/llvm/llvm-project/releases/download/llvmorg-$LLVM/llvm-project-$LLVM.src.tar.xz \
 && echo "$LLVM_SHA256  llvm.tar.xz" | sha256sum -c - \
 && tar -xf llvm.tar.xz \
      llvm-project-$LLVM.src/{llvm,clang,mlir,lld,compiler-rt,runtimes,libunwind,cmake,third-party,libc} \
 && rm llvm.tar.xz \
 && cmake -G Ninja -S llvm-project-$LLVM.src/llvm -B llvm-build \
      -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=OFF \
      -DLLVM_ENABLE_PROJECTS="clang;mlir;lld" -DLLVM_TARGETS_TO_BUILD=host -DLLVM_INSTALL_UTILS=ON \
      -DLLVM_ENABLE_RUNTIMES=compiler-rt -DCOMPILER_RT_BUILD_PROFILE=ON -DCOMPILER_RT_DEFAULT_TARGET_ONLY=ON \
      -DCOMPILER_RT_BUILD_BUILTINS=OFF -DCOMPILER_RT_BUILD_SANITIZERS=OFF -DCOMPILER_RT_BUILD_XRAY=OFF \
      -DCOMPILER_RT_BUILD_LIBFUZZER=OFF -DCOMPILER_RT_BUILD_MEMPROF=OFF -DCOMPILER_RT_BUILD_ORC=OFF \
      -DCOMPILER_RT_BUILD_GWP_ASAN=OFF -DCOMPILER_RT_BUILD_CTX_PROFILE=OFF \
      -DLLVM_BUILD_LLVM_DYLIB=OFF -DLLVM_LINK_LLVM_DYLIB=OFF -DMLIR_LINK_MLIR_DYLIB=OFF -DBUILD_SHARED_LIBS=OFF \
      -DCMAKE_INSTALL_PREFIX=/opt/llvm-23 -DLLVM_PARALLEL_LINK_JOBS=4 \
      -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DMLIR_INCLUDE_TESTS=OFF \
      -DCLANG_INCLUDE_TESTS=OFF -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
      -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_LIBEDIT=OFF \
 && cmake --build llvm-build -j$JOBS && cmake --install llvm-build > /dev/null \
 && rm -rf llvm-project-$LLVM.src
# clang uses the image's own GCC for the C++ standard library, as manylinux's compilers do.
RUN printf -- '--gcc-install-dir=%s\n' "$(dirname "$(gcc -print-libgcc-file-name)")" > /opt/llvm-23/bin/clang.cfg \
 && cp /opt/llvm-23/bin/clang.cfg /opt/llvm-23/bin/clang++.cfg \
 && printf '#include <print>\nint main() { std::println("{}", 23); }\n' > t.cpp \
 && /opt/llvm-23/bin/clang++ -std=c++23 t.cpp -o t && ./t \
 && /opt/llvm-23/bin/clang++ -std=c++23 -flto=full -fuse-ld=lld -fprofile-generate=/tmp/profile t.cpp -o t && ./t \
 && /opt/llvm-23/bin/llvm-profdata merge -o /tmp/t.profdata /tmp/profile && rm -r t t.cpp /tmp/profile /tmp/t.profdata
ENV MARBLE_LLVM_PREFIX=/opt/llvm-23 MARBLE_STATIC_MLIR_PREFIX=/opt/llvm-23

# The source tree has no Git history here: SOURCE_DATE_EPOCH is the commit's time, given by the caller
# (--build-arg SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)). MARBLE_PROFILE names a profile in the context (as
# /src/<its path>) to build with instead of a training run, as tools/build_wheel.sh says.
FROM toolchain AS wheel
ARG JOBS=8
ARG SOURCE_DATE_EPOCH=
ARG MARBLE_PROFILE=
ENV CMAKE_BUILD_PARALLEL_LEVEL=$JOBS SOURCE_DATE_EPOCH=$SOURCE_DATE_EPOCH MARBLE_PROFILE=$MARBLE_PROFILE
COPY . /src
WORKDIR /src
RUN tools/build_wheel.sh

FROM scratch AS out
COPY --from=wheel /src/dist/ /
