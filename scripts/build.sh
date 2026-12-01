#!/usr/bin/env bash
# Clone upstream kindlingai/gr8 at the exact tested base commit, apply patches/*.patch,
# and compile g6m4_ink2 (Inkling 2 Small engine) + export patched options.py into ./out/.
#
# Run on a DGX Spark (sm_121a) with the cluster stopped so unified RAM is free for nvcc.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GR8_REPO="${GR8_REPO:-https://github.com/kindlingai/gr8.git}"
GR8_BASE="f23ab483e68a59ec4903685d24b0ce517680a65e"
SRC_DIR="${ROOT_DIR}/gr8-src"
OUT_DIR="${ROOT_DIR}/out"

mkdir -p "${OUT_DIR}"

if [ ! -d "${SRC_DIR}/.git" ]; then
  echo "==> Cloning kindlingai/gr8 into ${SRC_DIR}"
  git clone "${GR8_REPO}" "${SRC_DIR}"
fi

cd "${SRC_DIR}"
echo "==> Checking out base commit ${GR8_BASE}"
git fetch origin "${GR8_BASE}" 2>/dev/null || true
git checkout --force "${GR8_BASE}"
git reset --hard "${GR8_BASE}"
git clean -fd

echo "==> Applying patch series from ${ROOT_DIR}/patches/"
for p in "${ROOT_DIR}"/patches/*.patch; do
  echo "  - $(basename "$p")"
  git apply --index "$p"
done

echo "==> Building MODEL=ink2 via gr8 scripts/build.sh bin"
MODEL=ink2 ./scripts/build.sh bin

cp -f "${SRC_DIR}/bin/g6m4_ink2" "${OUT_DIR}/g6m4_ink2"
cp -f "${SRC_DIR}/tools/launch/options.py" "${OUT_DIR}/options.py"
chmod +x "${OUT_DIR}/g6m4_ink2"

echo ""
echo "==> Build complete:"
ls -lh "${OUT_DIR}/g6m4_ink2" "${OUT_DIR}/options.py"
echo "Copy ${OUT_DIR}/g6m4_ink2 and ${OUT_DIR}/options.py to the same LOCAL_BIN_DIR on all four DGX Sparks."
