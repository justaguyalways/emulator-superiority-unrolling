"""
Copy the amplitude-mixed runs that already exist from October into the runs folder of the amplitude-mixing
study, so they are not trained again. A run is copied only if the configuration stored with it is identical
to the configuration this study would run (checked field by field). The October folder is only read.

Retraining gives the same numbers anyway (tests/test_ampmix.py retrains one and compares), so copying only
saves time. Each copied folder gets a note saying where it came from; its amplitude sweep is computed later
by the queue with the new code.

    python src/ampmix_import_october.py --seeds 3
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emusup  # noqa: E402
import ampmix  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    source = os.environ["AMPMIX_OCTOBER_RUNS"]
    os.makedirs(emusup.RUNS_DIR, exist_ok=True)
    copied = skipped = absent = 0
    for cell in ampmix.all_cells(range(args.seeds)):
        cfg = ampmix.make_cfg(**cell)
        src, dst = os.path.join(source, cfg.name()), emusup.run_dir(cfg)
        summary = os.path.join(src, "summary.json")
        if not (os.path.exists(summary) and os.path.exists(os.path.join(src, "model.eqx"))):
            absent += 1
            continue
        stored, wanted = emusup.config_from_summary(summary).to_json(), cfg.to_json()
        stored.pop("tag"), wanted.pop("tag")  # the label does not change the experiment
        if stored != wanted:
            raise SystemExit(f"configuration mismatch for {cfg.name()}; nothing copied for it")
        if os.path.exists(dst):
            skipped += 1
            continue
        tmp = dst + ".importing"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src, tmp)
        with open(os.path.join(tmp, "IMPORTED_FROM_OCTOBER.txt"), "w") as f:
            f.write(f"Copied unchanged from the October 2026 runs folder: {cfg.name()}\n")
        os.replace(tmp, dst)
        copied += 1
        print("copied", cfg.name(), flush=True)
    print(f"copied {copied}, already present {skipped}, not in the October folder {absent}")


if __name__ == "__main__":
    main()
