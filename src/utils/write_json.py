import json

def write_json(path, value):
    json_text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str)
    path.write_text(json_text + "\n", encoding="utf-8")
