"""Publish task-level control preferences from independent paired development runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .report_libero_iteration import check_pairs, read_method

ROUTES = ("native", "atomic")
EVAL_SEEDS = tuple(range(1, 11))


def compile_memory(native_path: Path, atomic_path: Path) -> dict:
    native = read_method(native_path, "memspec")
    atomic = read_method(atomic_path, "memspec")
    check_pairs(native, atomic)
    runs = [
        json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        for folder in (native_path, atomic_path)
    ]
    if any(run["memspec_adapter"]["strategy"] != route for run, route in zip(runs, ROUTES, strict=True)):
        raise ValueError("Development inputs must use the two declared control strategies")
    if runs[0]["settings"] != runs[1]["settings"] or runs[0]["checkpoint"] != runs[1]["checkpoint"]:
        raise ValueError("Development strategies require the same model and episode budgets")
    seeds = sorted({key[2] for key in native})
    if len(seeds) < 3 or set(seeds).intersection(EVAL_SEEDS):
        raise ValueError("Route memory requires at least three independent development seeds")
    sources = {"native": str(native_path.resolve()), "atomic": str(atomic_path.resolve())}
    entries = []
    for suite, task in sorted({key[:2] for key in native}):
        trials = []
        instruction = native[(suite, task, seeds[0])]["instruction"]
        for seed in seeds:
            a, b = native[(suite, task, seed)], atomic[(suite, task, seed)]
            trials.append({"seed": seed, "native_success": a["success"], "atomic_success": b["success"],
                           "native_trace": a["trace"], "atomic_trace": b["trace"]})
        wins = sum(t["atomic_success"] and not t["native_success"] for t in trials)
        losses = sum(t["native_success"] and not t["atomic_success"] for t in trials)
        entries.append({
            "suite": suite, "task": task, "instruction": instruction,
            "route": "atomic" if wins - losses >= 2 else "native",
            "atomic_wins": wins, "atomic_losses": losses, "trials": trials,
        })
    return {"version": 1, "development_seeds": seeds, "sources": sources,
            "default_route": "native", "entries": entries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--atomic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    memory = compile_memory(args.native, args.atomic)
    args.output.write_text(json.dumps(memory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for entry in memory["entries"]:
        print(f"{entry['suite']} task {entry['task']:02d}: {entry['route']} "
              f"({entry['atomic_wins']} atomic wins, {entry['atomic_losses']} losses)")


if __name__ == "__main__":
    main()
