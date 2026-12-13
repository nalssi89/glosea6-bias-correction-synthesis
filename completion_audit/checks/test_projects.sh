#!/bin/sh
# Run the three existing Python suites without writing caches in the source trees.
set -eu
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
status=0
for project in claude gemini gpt; do
    echo "$project"
    (cd "$project" && .venv/bin/python -B -m pytest -o addopts= -p no:cacheprovider -q -ra tests) || status=1
done
exit "$status"
