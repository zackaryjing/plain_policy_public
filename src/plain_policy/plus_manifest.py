"""Select a reproducible Object robustness screen from the upstream registry."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import runpy
import subprocess


SUITE = "libero_object"
CATEGORIES = ("Camera Viewpoints", "Objects Layout", "Robot Initial States")


def build_manifest(plus_root, vanilla_bddl, seed=0, count=5):
    benchmark = plus_root / "benchmark"
    names = runpy.run_path(str(benchmark / "libero_suite_task_map.py"))["libero_task_map"][SUITE]
    rows = json.loads((benchmark / "task_classification.json").read_text())[SUITE]
    if [row["name"] for row in rows] != names or [row["id"] for row in rows] != list(range(1, len(names) + 1)):
        raise ValueError("upstream metadata does not match the LIBERO-Plus task order")
    base_names = sorted(path.stem for path in (vanilla_bddl / SUITE).glob("*.bddl"))
    if len(base_names) != 10:
        raise ValueError("expected the ten original Object tasks")
    candidates = defaultdict(list)
    for row in rows:
        if row["category"] not in CATEGORIES:
            continue
        matches = [base for base in base_names if row["name"].startswith(base + "_")]
        if len(matches) != 1:
            raise ValueError(f'no unique base task for {row["name"]}')
        base = matches[0]
        candidates[base, row["category"]].append(
            {**row, "index": row["id"] - 1, "base_language": base.replace("_", " ")}
        )
    rng = random.Random(seed)
    samples = {
        (base, category): rng.sample(candidates[base, category], count)
        for base in base_names
        for category in CATEGORIES
    }
    variants = [samples[base, category][i] for i in range(count)
                for base in base_names for category in CATEGORIES]
    revision = subprocess.check_output(
        ["git", "-C", str(plus_root), "rev-parse", "HEAD"], text=True
    ).strip()
    return {"suite": SUITE, "source_commit": revision, "sample_seed": seed,
            "variants_per_task_category": count, "variants": variants}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plus-root", type=Path, required=True)
    parser.add_argument("--vanilla-bddl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest(args.plus_root, args.vanilla_bddl)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f'Selected {len(manifest["variants"])} Object variants')


if __name__ == "__main__":
    main()
