import json
from visible import d


def save(name, obj):
    (d / name).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))
