"""Settings of one teacher-student pair: configs/defaults.json overridden by configs/<pair>.json."""
import json
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]

# Names shared by the trainers and the job graph. Both need no model library.
CTPD_VARIANTS = ("origin", "average", "random", "student_est", "teacher_student", "student_ref")
TWINPATH_CANDIDATES = ("tp_main", "tp_span", "tp_full")   # complete runs, the final choice is one of them
TWINPATH_ABLATIONS = ("tp_nll", "tp_joint", "tp_pair", "tp_offpolicy")
CONTROLS = ("dpo", "dpo_nll", "ctpd_origin", "ctpd_nll")
PROFILES = ("study", "fast", "balanced", "quality")
MIX_GRID = (0.25, 0.5, 0.75)


def quality(cfg):
    return getattr(cfg, "profile", "study") == "quality"


def focused(cfg):
    return getattr(cfg, "profile", "study") in ("fast", "balanced", "quality")


def pilot_options(cfg, name):
    options = vars(vars(cfg.twinpath.grid)[name]).copy()
    if name == "tp_calibrated":
        alpha = read_json(cfg.out/"calibration.json")["alpha"]
        if alpha not in MIX_GRID:
            raise ValueError(f"Invalid calibrated alpha {alpha}")
        options["alpha"] = alpha
    return options


def reuse_pilot(cfg):
    return focused(cfg) and cfg.twinpath.rounds > 1


def round_checkpoint(cfg, branch, k):
    """Both generation and the next optimizer must read the same FP32 round checkpoint."""
    folder = cfg.out/"models"
    if branch == "tp_main" and k == 1 and reuse_pilot(cfg):
        choice = read_json(cfg.out/"select.json")
        name = choice["chosen"]
        if name not in dense_candidates(cfg):
            raise ValueError(f"Invalid first-round checkpoint {name}")
        record = read_json(folder/name/"training.json")
        expected = pilot_options(cfg, name)
        if (record.get("job") != name or record.get("train_seed") != cfg.train_seed
                or not record.get("matched prompts") or record.get("precision") != "float32"
                or record.get("schedule rounds") != cfg.twinpath.rounds
                or any(record["options"].get(k) != v or choice.get(k) != v for k, v in expected.items())):
            raise ValueError(f"Incompatible first-round checkpoint {name}. Use a fresh run directory.")
        return folder/name
    return folder/f"{branch}_r{k}"


def control_trials(cfg, name):
    """The unsuffixed job uses the configured first rate. Other rates get independent checkpoints."""
    return {name if i == 0 else f"{name}_lr{i+1}": lr for i, lr in enumerate(cfg.control_lrs)}


def selected_model(cfg, name):
    """Resolve a canonical control name only for held-out evaluation, never during training or tuning."""
    path = cfg.out/"select_final.json"
    if name not in CONTROLS or not path.exists():
        return name
    choices = read_json(path).get("controls", {})
    if not choices:   # earlier runs stored one model per control
        return name
    chosen = choices[name]["chosen"]
    if chosen not in control_trials(cfg, name):
        raise ValueError(f"Invalid selected checkpoint {chosen} for {name}")
    return chosen


def dense_candidates(cfg):
    """Single-path runs are diagnostic ablations of the two-path method."""
    grid = vars(cfg.twinpath.grid)
    names = [name for name, v in grid.items() if getattr(v, "paths", "student") == "twin"]
    if not names:
        raise ValueError("The dense grid needs at least one two-path setting")
    return names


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


# The measured commit of each chosen Hugging Face model, the same for every pair.
REVISIONS = read("defaults").get("revisions", {})


@lru_cache(maxsize=None)
def local(name):
    """The cache folder of a pinned model, so that every library reads the measured revision. Other names, such as
    checkpoints trained here, stay as they are."""
    name = str(name)
    revision = REVISIONS.get(name)
    if revision is None:
        return name
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(name, revision=revision, local_files_only=True)
    except Exception as error:
        raise RuntimeError(f"{name} at revision {revision[:12]} is not in the Hugging Face cache. "
                           "Run python -m twinpath.download first.") from error


def load(pair):
    settings = merge(read("defaults"), read(pair))
    profile = os.environ.get("TWINPATH_PROFILE", "study")
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile}")
    if profile in ("balanced", "quality"):
        grid = settings["twinpath"]["grid"]
        grid["tp_twin_balanced"] = grid["tp_twin_stop"] | {"equal_answers": True}
        if profile == "quality":
            for name, alpha in (("tp_pre", 0.), ("tp_post", 1.), ("tp_calibrated", None)):
                grid[name] = grid["tp_twin"] | {"alpha": alpha, "stop_anchor": 1.}
    cfg = namespace(settings)
    cfg.pair, cfg.raw, cfg.profile = pair, settings, profile
    if not cfg.control_lrs or any(not 0 < rate < float("inf") for rate in cfg.control_lrs):
        raise ValueError("control_lrs must contain positive finite learning rates")
    # Keep the held-out splits and evaluation draws fixed when repeating the training.
    cfg.train_seed = int(os.environ.get("TWINPATH_TRAIN_SEED", cfg.seed))
    if not 0 <= cfg.train_seed < 2**31:
        raise ValueError("Training seed must be between 0 and 2147483647")
    cfg.run_name = pair if cfg.train_seed == cfg.seed else f"{pair}-seed{cfg.train_seed}"
    if focused(cfg):
        cfg.run_name += f"-{profile}"
    cfg.out = runs_root()/cfg.run_name
    return cfg


def runs_root():
    """TWINPATH_RUNS, or runs/ in this repository: the folder that holds one run folder per pair, seed and profile."""
    return Path(os.environ.get("TWINPATH_RUNS", ROOT/"runs"))


def pairs():
    """The pairs of the full study, the cheaper one first, without the smoke test and the light run."""
    found = {p.stem for p in (ROOT/"configs").glob("*.json")}-{"defaults", "smoke", "light"}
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
