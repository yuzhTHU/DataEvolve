#!/usr/bin/env bash
root=$(cd -- "$(dirname -- "$0")/.." && pwd) || exit 1
exec "$root/venv/bin/python" "$root/scripts/261201细网格活动提取.py" "$@"
