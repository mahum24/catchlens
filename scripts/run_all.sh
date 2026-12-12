#!/bin/sh
# Everything, in order, from an empty checkout.
set -e
cd "$(dirname "$0")/.."
[ -d .venv ] || python3 -m venv .venv
./.venv/bin/pip install -q --upgrade pip
./.venv/bin/pip install -q -e '.[deep,dev]'
./.venv/bin/catchlens fetch
./.venv/bin/python -m pytest -q
./.venv/bin/catchlens run
./.venv/bin/python scripts/make_charts.py
./.venv/bin/python scripts/make_readme.py
