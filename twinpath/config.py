"""Settings of one teacher-student pair: configs/defaults.json overridden by configs/<pair>.json."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]

# Names shared by the trainers and the job graph. Both need no model library.
CTPD_VARIANTS = ("origin", "average", "random", "student_est", "teacher_student", "student_ref")
TWINPATH_ABLATIONS = ("tp_joint", "tp_pair", "tp_offpolicy")


def merge(base, own):
    out = dict(base)
    for key, value in own.items():
        both = isinstance(value, dict) and isinstance(base.get(key), dict)
        out[key] = merge(base[key], value) if both else value
    return out


def namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: namespace(v) for k, v in value.items()})
    return value


def read(name):
    return json.loads((ROOT/"configs"/f"{name}.json").read_text(encoding="utf-8"))


def load(pair):
    settings = merge(read("defaults"), read(pair))
    cfg = namespace(settings)
    cfg.pair, cfg.raw = pair, settings
    cfg.out = Path(os.environ.get("TWINPATH_RUNS", ROOT/"runs"))/pair
    return cfg


def pairs():
    """The pairs that can be run by name, the cheaper one first, smoke test excluded."""
    found = {p.stem for p in (ROOT/"configs").glob("*.json")}-{"defaults", "smoke"}
    order = ["7b1b", "14b8b"]
    return [p for p in order if p in found]+sorted(found-set(order))


def write_json(path, value):
    """Write through a temporary file, so a killed job never leaves a half-written result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+".tmp")
    # json escapes line separators inside strings, so one line is always one row.
    temp.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    temp.replace(path)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]
