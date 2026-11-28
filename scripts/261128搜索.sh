#!/usr/bin/env bash
set -eu
root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
exec "$root/venv/bin/python" -u "$root/scripts/261128搜索.py" "$@"
