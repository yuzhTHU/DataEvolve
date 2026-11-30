#!/usr/bin/env bash
root=$(cd -- "$(dirname -- "$0")/.." && pwd) || exit 1
if [[ ! -x "$root/venv/bin/python" ]]; then
    echo "缺少项目 Python 环境，请先配置 $root/venv。" >&2
    exit 1
fi
export DATAEVOLVE_SEARCH_PROG="$0"
exec "$root/venv/bin/python" "$root/scripts/261128搜索.py" "$@"
