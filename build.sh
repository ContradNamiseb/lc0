#!/usr/bin/env bash

set -e

# Move to this script's directory.
CDPATH= cd -- "$(dirname -- "$0")"

case $1 in
  plain|debug|debugoptimized|release|minsize)
    BUILDTYPE=$1
    shift
    ;;
  *)
    BUILDTYPE=release
    ;;
esac

BUILDDIR=build/${BUILDTYPE}

EXTRA_ARGS=()
if [ -n "${VULKAN_SDK:-}" ]; then
  export PATH="${VULKAN_SDK}/bin:${PATH}"
  export PKG_CONFIG_PATH="${VULKAN_SDK}/lib/pkgconfig:${VULKAN_SDK}/share/pkgconfig:${PKG_CONFIG_PATH:-}"
  if [ -f "${VULKAN_SDK}/include/vulkan/vulkan.h" ]; then
    HAS_VULKAN_INCLUDE=0
    for arg in "$@"; do
      case "${arg}" in
        -Dvulkan_include=*) HAS_VULKAN_INCLUDE=1 ;;
      esac
    done
    if [ "${HAS_VULKAN_INCLUDE}" -eq 0 ]; then
      EXTRA_ARGS+=("-Dvulkan_include=${VULKAN_SDK}/include")
    fi
  fi
fi

MESON=$(PATH="${PATH}:${HOME}/.local/bin" command -v meson || :)
MESON=${MESON:?"Could not find meson. Is it installed and in PATH?"}

if [ -f "${BUILDDIR}/build.ninja" ]
then
  "${MESON}" configure "${BUILDDIR}" -Dbuildtype="${BUILDTYPE}" -Dprefix="${INSTALL_PREFIX:-/usr/local}" "${EXTRA_ARGS[@]}" "$@"
else
  "${MESON}" setup "${BUILDDIR}" --buildtype "${BUILDTYPE}" --prefix "${INSTALL_PREFIX:-/usr/local}" "${EXTRA_ARGS[@]}" "$@"
fi

"${MESON}" compile -C "${BUILDDIR}"

if [ -n "${INSTALL_PREFIX}" ]
then
  "${MESON}" install -C "${BUILDDIR}"
fi
