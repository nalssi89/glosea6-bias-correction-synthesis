# Repository Guidelines

## Project Structure

`claude/`, `gemini/`, and `gpt/` independently implement GloSea6 temperature and precipitation bias correction for the Korean Peninsula. Each installs a package named `ocp`. Keep their virtual environments separate.

- Each project has Python modules in `src/ocp/`, YAML settings in `configs/`, experiment drivers in `scripts/`, and pytest cases in `tests/`.
- Treat `Glosea6/`, `ERA5_ASOS/`, and `Pre_Task/` as read-only inputs. Keep processed data in each project's `data/interim/` and forecasts in `results/`.
- Read `docs/implementation_plan.md` for the experiment design. `final_synthesis/` compares the three implementations and generates charts, a report, and a dashboard.
- Follow `gpt/dashboard/AGENTS.md` when editing that dashboard.

## Setup and Local Runs

Run commands inside the implementation you're changing. Use `uv sync --python 3.12 --extra dev` in `claude/` or `gemini/`. In `gpt/`, use `uv sync --python 3.12`. Both commands install the local package and test dependencies.

In `gpt/`, run `.venv/bin/ocp-run P0` if you need to prepare the archive. This example writes four NetCDF files covering weekly and monthly forecasts for both variables. Choose a Monday for `--init`.

```sh
.venv/bin/ocp-correct --init 20260727 --archive data/interim \
  --obs ../ERA5_ASOS/korea_era5_asos66_daily_1991_2026.nc \
  --config configs/operational.yaml --out results/example/20260727
```

For a full comparison, follow section 13 of `final_synthesis/README.md` from the repository root. Prepare the archive before running the numbered scripts in order.

## Coding Style and Naming

Use four spaces for Python indentation, `snake_case` for functions and modules, and `PascalCase` for classes. Match the surrounding code's formatting. No shared Python formatter or linter is configured. Use `YYYYMMDD` for initialization dates.

## Testing

Run `.venv/bin/pytest -q` in the affected project. Prepare P0 data first for archive tests. In `gemini/`, add `-m "not slow"` for a quick pass that skips the full CLI leakage check.

Name tests `tests/test_*.py` and functions `test_*`. No minimum coverage is configured. For changes to training windows, verify that modifying future observations leaves earlier forecasts unchanged.

## Commit and Pull Request Recommendations

This checkout has no Git history to establish a commit convention. Use a short, imperative subject such as `Fix leap-day handling in Gemini climatology`.

In pull requests, name the affected implementation, link relevant issues, and list the tests run. Include before-and-after scores for model changes or screenshots for dashboard changes.
