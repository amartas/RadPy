#!/bin/bash

# Builds libradpy.so into the package (radpy/kokkos/lib).
#
#   build.sh [sm80|sm86|sm89|sm90|sm100|sm120] [--wf64]
#
# Without an architecture, the script reads the compute capability of the
# first GPU from nvidia-smi.  --wf64 makes the transport kernel use 64-bit
# floats for its work type.
#
# Environment variables:
#   CUDA_HOME           CUDA toolkit (default /usr/local/cuda)
#   NJ                  number of build jobs (default: all cores)
#   RADPY_KOKKOS_ROOT   an installed Kokkos to use.  The script then does not
#                       download or build Kokkos
#   RADPY_KOKKOS_CACHE  directory for the Kokkos source and for the build trees
#                       of Kokkos and of the library (default ~/.cache/radpy/kokkos)
#   BUILD_DIR, LIB_DIR  build tree and output directory of the library

set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ARCH=""
WF64=OFF
for a in "$@"; do
  case "$a" in
    --wf64) WF64=ON ;;
    sm*)    ARCH="$a" ;;
    *) echo "unknown argument $a"; exit 1 ;;
  esac
done
if [ -z "$ARCH" ]; then
  CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1)"
  if [ -z "$CAP" ]; then
    echo "nvidia-smi gave no compute capability; give the architecture (for example sm80)"
    exit 1
  fi
  ARCH="sm${CAP//./}"
  echo "GPU compute capability $CAP: architecture $ARCH"
fi
case "$ARCH" in
  sm80)  KARCH=AMPERE80 ;;
  sm86)  KARCH=AMPERE86 ;;
  sm87)  KARCH=AMPERE87 ;;
  sm89)  KARCH=ADA89 ;;
  sm90)  KARCH=HOPPER90 ;;
  sm100) KARCH=BLACKWELL100 ;;
  sm103) KARCH=BLACKWELL103 ;;
  sm120) KARCH=BLACKWELL120 ;;
  sm121) KARCH=BLACKWELL121 ;;
  *) echo "unknown architecture $ARCH (sm80, sm86, sm87, sm89, sm90, sm100, sm103, sm120, sm121)"; exit 1 ;;
esac
CUARCH="${ARCH#sm}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
NJ="${NJ:-$(nproc)}"
CACHE="${RADPY_KOKKOS_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/radpy/kokkos}"
mkdir -p "$CACHE"
if [ -n "$RADPY_KOKKOS_ROOT" ]; then
  INSTALL="$RADPY_KOKKOS_ROOT"
else
  if [ ! -d "$CACHE/kokkos" ]; then
    git clone --depth 1 --branch 5.2.2 https://github.com/kokkos/kokkos.git "$CACHE/kokkos"
  fi
  INSTALL="$CACHE/install-$ARCH"
  if [ ! -f "$INSTALL/lib/cmake/Kokkos/KokkosConfig.cmake" ]; then
    cmake -S "$CACHE/kokkos" -B "$CACHE/build-$ARCH" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$INSTALL" \
      -DCMAKE_CXX_COMPILER=g++ \
      -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DCMAKE_CXX_STANDARD=20 \
      -DBUILD_SHARED_LIBS=OFF \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DKokkos_ENABLE_CUDA=ON \
      -DKokkos_ARCH_$KARCH=ON \
      -DKokkos_ENABLE_SERIAL=ON \
      -DKokkos_ENABLE_CUDA_LAMBDA=ON \
      -DKokkos_ENABLE_CUDA_CONSTEXPR=ON
    cmake --build "$CACHE/build-$ARCH" -j "$NJ" --target install
  fi
fi
BUILD="${BUILD_DIR:-$CACHE/lib-$ARCH}"
LIB_DIR="${LIB_DIR:-$HERE/lib}"
cmake -S "$HERE" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DKokkos_ROOT="$INSTALL" \
  -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_CUDA_ARCHITECTURES=$CUARCH \
  -DRADPY_IMC_WF64=$WF64 \
  -DRADPY_LIB_DIR="$LIB_DIR"
cmake --build "$BUILD" -j "$NJ"
ls -la "$LIB_DIR/libradpy.so"
