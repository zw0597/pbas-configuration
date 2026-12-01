#!/usr/bin/env bash
# Fetch the two modules of the official PBAS implementation (MIT License, Qiyu Chen)
# that the profiling scripts import. Pinned to the commit used for this study's analysis.
set -euo pipefail
COMMIT=761717361d1721133a578875a4af22b2d231ba9e
DEST="$(cd "$(dirname "$0")" && pwd)/pbas"
mkdir -p "$DEST"
for f in common.py model.py LICENSE; do
  curl -fsSL "https://raw.githubusercontent.com/cqylunlun/PBAS/${COMMIT}/${f}" -o "${DEST}/${f}"
done
echo "PBAS modules written to ${DEST}"
