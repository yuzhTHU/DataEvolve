#!/usr/bin/env bash
set -eu
out=${1:-"results/scripts/261128三项指标测速/$(date +%y%m%d-%H%M%S)"}
venv/bin/python scripts/261128三项指标测速.py timings --output "$out"
venv/bin/python scripts/261128三项指标测速.py compare --output "$out"
