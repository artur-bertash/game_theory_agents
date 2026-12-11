#!/usr/bin/env bash
# Build the original Fortran strategies of Axelrod's second tournament.
# Needs gfortran (macOS: `brew install gcc`). Output: vendor/TourExec/bin/libstrategies.so
set -euo pipefail
cd "$(dirname "$0")/.."
REV=498b073  # pinned TourExec commit
if [ ! -d vendor/TourExec ]; then
  git clone -q https://github.com/Axelrod-Python/TourExec.git vendor/TourExec
fi
git -C vendor/TourExec checkout -q "$REV"
make -C vendor/TourExec >/dev/null 2>&1
echo "built vendor/TourExec/bin/libstrategies.so"
