#!/bin/sh
# Usage: sh completion_audit/checks/replay.sh "$(mktemp -d)"
# Use a new, empty scratch directory. The caller owns the replay copy.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "${1:?supply a new empty directory}"
[ -z "$(ls -A .)" ] || { echo 'Scratch directory must be empty.' >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.cache" npm_config_offline=true
for project in gpt claude gemini ERA5_ASOS Glosea6 Pre_Task; do ln -s "$ROOT/$project" "$project"; done
# Resolve the pre-installed chart renderer locally, including the npx package alias.
if command -v ztd-charts >/dev/null && [ -d "$(npm root -g)/ztd-charts-cli" ]; then
    mkdir -p node_modules/.bin
    ln -s "$(npm root -g)/ztd-charts-cli" node_modules/ztd-charts-cli
    ln -s "$(command -v ztd-charts)" node_modules/.bin/ztd-charts-cli
    ln -s "$(command -v ztd-charts)" node_modules/.bin/ztd-charts
fi
mkdir -p final_synthesis/work/archive final_synthesis/dashboard
cp -R "$ROOT/final_synthesis/src" "$ROOT/final_synthesis/config" final_synthesis/
cp "$ROOT/final_synthesis/dashboard/template.html" final_synthesis/dashboard/
tar xzf Glosea6/GLOSEA6_KOREA_GRID_t15m_prcp_20220307-20260727_8week_3mon.tar.gz -C final_synthesis/work/archive
# Optional second argument is a verified step-01 snapshot from a previous replay.
# Copy it into scratch for a second pass. Omit the argument for clean regeneration.
if [ "$#" = 2 ]; then
    seed="$2/final_synthesis/work/members"
    [ "$(find "$seed" -name 'ocp_*.nc' | wc -l)" -eq 6440 ] || exit 1
    echo 'Second pass using 6440 freshly regenerated model files from the first pass.'
    cp -R "$seed" final_synthesis/work/members
fi
for step in 01_run_models 02_score 03_analyze 05_final_product 06_report 04_figures 07_dashboard; do
    date "+%Y-%m-%d %T %Z   $step"
    gemini/.venv/bin/python -B -u "final_synthesis/src/$step.py"
    if [ "$step" = '01_run_models' ]; then
        count=$(find final_synthesis/work/members -name 'ocp_*.nc' | wc -l)
        [ "$count" -eq 6440 ] || { echo "Found $count of 6440 forecast files"; exit 1; }
    fi
done
for path in README.md dashboard/index.html charts/lead_skill.png charts/reliability.png charts/prcp_week_mix.png charts/t15m_week_reference.png output/20260727/area_summary.csv; do
    [ -s "final_synthesis/$path" ] || { echo "Missing $path"; exit 1; }
done
date '+%Y-%m-%d %T %Z   done'
