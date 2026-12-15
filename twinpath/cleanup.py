"""Remove the full-precision checkpoints between the on-policy rounds. Only the last round is evaluated."""
import argparse
import shutil

from .config import load


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    args = parser.parse_args(argv)
    models = load(args.pair).out/"models"
    for branch in ("tp_main", "tp_kd"):
        for folder in models.glob(f"{branch}_r[0-9]*"):
            if not folder.name.removeprefix(f"{branch}_r").isdigit():
                continue
            size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
            shutil.rmtree(folder)
            print(f"removed {folder.name}, {size/1e9:.0f} GB", flush=True)


if __name__ == "__main__":
    main()
