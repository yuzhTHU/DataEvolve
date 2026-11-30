import json
from pathlib import Path
from tempfile import TemporaryDirectory


def write_json(path, value):
    """Replace the previous snapshot only after the new JSON file has closed."""
    json_text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(json_text + "\n", encoding="utf-8")
        staged.replace(path)
