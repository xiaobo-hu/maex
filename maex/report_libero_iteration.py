"""Compare an accepted LIBERO-PRO run with a complete candidate run."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np


def read_method(root: Path, method: str) -> dict[tuple[str, int, int], dict]:
    rows = {}
    for path in sorted((root / "runs").glob(f"*/*/*/{method}/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if not result["valid"]:
            raise ValueError(f"Episode requires an infrastructure retry: {path}")
        key = result["suite"], result["task"], result["seed"]
        rows[key] = result
    return rows


def check_pairs(reference: dict, candidate: dict) -> None:
    if not reference or reference.keys() != candidate.keys():
        raise ValueError(f"Case coverage differs: {len(reference)} reference and {len(candidate)} candidate")
    for key, first in reference.items():
        second = candidate[key]
        if (
            first["initial_sha256"] != second["initial_sha256"]
            or first["initial_views_sha256"] != second["initial_views_sha256"]
            or not np.allclose(first["settled_state"], second["settled_state"], atol=1e-8, rtol=0)
        ):
            raise ValueError(f"Paired observation or simulator state differs: {key}")


def summarize(candidate_path: Path, previous_path: Path, bare_path: Path, label: str, previous_label: str) -> str:
    bare = read_method(bare_path, "pi05")
    previous = read_method(previous_path, "memspec")
    candidate = read_method(candidate_path, "memspec")
    check_pairs(bare, previous)
    check_pairs(previous, candidate)
    versions = {"裸 π₀.₅": bare, previous_label: previous, label: candidate}

    lines = [
        f"# {label} 全量配对对比", "",
        f"{len(candidate)} 个用例的源初态、稳定后物理状态与双视角图像均匹配。", "",
        "| 方法 | Long Task | Long Swap | 总体 SR | 平均物理步 | 平均墙钟秒 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, results in versions.items():
        overall = list(results.values())
        rates = []
        for suite in ("long-task", "long-swap"):
            group = [row["success"] for row in overall if row["suite"] == suite]
            rates.append(f"{sum(group)}/{len(group)}")
        sr = mean(r["success"] for r in overall)
        steps = mean(r["steps"] for r in overall)
        seconds = mean(r["seconds"] for r in overall)
        lines.append(f"| {name} | {rates[0]} | {rates[1]} | {sr:.1%} | {steps:.1f} | {seconds:.1f} |")

    route = Counter()
    stop = Counter()
    gate = Counter()
    planner_calls = []
    vision_calls = []
    for row in candidate.values():
        trace = json.loads((candidate_path / row["trace"]).read_text(encoding="utf-8"))
        details = trace["episode"]["details"]
        journal = details["journal"]
        events = {event["event"] for event in journal}
        if "native_policy_yielded" in events:
            mode = "repair"
        elif "native_policy_started" in events:
            mode = "native"
        else:
            mode = "atomic"
        route[mode, row["success"]] += 1
        planner_calls.append(details["model_calls"]["planner"])
        vision_calls.append(details["model_calls"]["observer"])
        if not row["success"]:
            stop[row["terminal_status"]] += 1
            gate.update({event["reason"] for event in journal
                         if event["event"] == "evidence_gate" and not event["admitted"]})
    wins = sum(candidate[k]["success"] and not previous[k]["success"] for k in candidate)
    losses = sum(previous[k]["success"] and not candidate[k]["success"] for k in candidate)
    lines.extend([
        "",
        f"相对 {previous_label} 新解 {wins} 局，失去 {losses} 局。完整指令阶段成功 {route['native', True]} 局，"
        f"接管后成功 {route['repair', True]}/{route['repair', False] + route['repair', True]} 局，"
        f"直接子任务执行成功 {route['atomic', True]}/{route['atomic', False] + route['atomic', True]} 局。"
        f"每局平均 Planner 与视觉调用分别为 {mean(planner_calls):.2f}、{mean(vision_calls):.2f} 次。",
        "",
        f"失败终止分布为 {dict(stop)}。有退回核验记录的失败局中，"
        f"常见门控原因及涉及局数为 {dict(gate.most_common(5))}。",
        "",
        "墙钟取各批实际工位并发口径。代码、模型和仿真记录见各版本清单。",
        "",
        "## 逐任务",
        "",
        f"| Suite | Task | 裸 π₀.₅ | {previous_label} | {label} | {label} 净变化 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for suite, task in sorted({(key[0], key[1]) for key in candidate}):
        keys = [key for key in candidate if key[:2] == (suite, task)]
        counts = [sum(results[key]["success"] for key in keys) for results in versions.values()]
        n = len(keys)
        lines.append(f"| {suite} | {task} | {counts[0]}/{n} | {counts[1]}/{n} | {counts[2]}/{n} | {counts[2] - counts[1]:+} |")
    lines.extend([
        "",
        f"原始记录见 [本轮逐局数据]({candidate_path}/episodes.csv) · "
        f"[上版逐局数据]({previous_path}/episodes.csv) · [裸策略逐局数据]({bare_path}/episodes.csv)。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--bare", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--previous-label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.candidate.resolve(), args.previous.resolve(), args.bare.resolve(),
                       args.label, args.previous_label)
    args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
