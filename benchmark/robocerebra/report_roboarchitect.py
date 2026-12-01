"""Write the paired report for a completed RoboArchitect unseen-scenes run."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class Episode:
    condition: str
    case: str
    success: bool
    subtask_completion: float | None
    steps: int
    seconds: float
    error: str | None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def episode_key(record):
    return tuple(record[field] for field in (
        "task_id", "scenario_id", "environment_seed", "policy_seed", "horizon",
    ))


def load_evaluation(root, expected):
    outcomes = {}
    official = read_json(root / "result.json")
    for path in sorted((root / "evaluation" / "episodes").glob("*/episode.json")):
        record = read_json(path)
        key = episode_key(record["key"])
        if key in outcomes:
            raise ValueError(f"Duplicate episode {key}")
        _, condition, case = key[0].split("::")
        if record["state"] == "complete":
            metrics = read_json(path.with_name("benchmark_metrics.json"))
            if metrics["success"] != record["success"]:
                raise ValueError(f"Success fields differ in {path}")
            progress = metrics["subtask_completion"]
        elif record["state"] == "error":
            progress = None
        else:
            raise ValueError(f"Unexpected episode state in {path}")
        outcomes[key] = Episode(
            condition, case, bool(record["success"]), progress, record["steps"],
            (record["finished_ns"] - record["started_ns"]) / 1e9, record["error"],
        )
    if set(outcomes) != expected:
        raise ValueError(f"{root}: missing {len(expected - outcomes.keys())}, extra {len(outcomes.keys() - expected)}")
    if official["errored_episodes"] != sum(item.error is not None for item in outcomes.values()):
        raise ValueError(f"Error count differs in {root}")
    measured = mean(item.success for item in outcomes.values())
    if not math.isclose(measured, official["score"]["value"], abs_tol=1e-12):
        raise ValueError(f"Balanced scene split success and official macro score differ in {root}")
    return outcomes


def metric_cells(episodes):
    completed = [item for item in episodes if item.error is None]
    successes = sum(item.success for item in episodes)
    success = f"{100 * successes / len(episodes):.2f}%（{successes}/{len(episodes)}）"
    if not completed:
        return success, "—", "—", "—"
    progress = mean(item.subtask_completion for item in completed)
    return (
        success, f"{100 * progress:.2f}%", f"{mean(item.steps for item in completed):.1f}",
        f"{mean(item.seconds for item in completed):.1f}",
    )


def paired_row(label, starting, final):
    a = metric_cells(starting)
    b = metric_cells(final)
    difference = 100 * (mean(item.success for item in final) - mean(item.success for item in starting))
    values = [label, f"{a[0]} / {b[0]}", f"{difference:+.2f} pp"]
    values.extend(f"{before} / {after}" for before, after in zip(a[1:], b[1:]))
    return "| " + " | ".join(values) + " |"


def write_report(root):
    experiment = read_json(root / "experiment.json")
    split = read_json(root / "provenance" / "official-scene-split.json")
    expected = {episode_key(row) for row in split["held_out"]}
    by_case = Counter(key[0] for key in expected)
    if len(by_case) != 60 or set(by_case.values()) != {5} or len(split["held_out"]) != 300:
        raise ValueError("Expected five held-out episodes for each of the 60 RoboCerebra cases")
    if set(episode_key(row) for row in split["training"]) & expected:
        raise ValueError("Optimization and held-out trials overlap")
    starting = load_evaluation(root / "held_out" / "starting", expected)
    final = load_evaluation(root / "held_out" / "final", expected)
    final_iteration = read_json(root / "final" / "final.json")["from"]
    digest = hashlib.sha256((root / "final" / "harness" / "harness.py").read_bytes()).hexdigest()
    initial_errors = sum(item.error is not None for item in starting.values())
    final_errors = sum(item.error is not None for item in final.values())
    gains = sum(not starting[key].success and final[key].success for key in expected)
    losses = sum(starting[key].success and not final[key].success for key in expected)
    columns = [
        "| 条件或 case | 整局成功率 | 成功率变化 | 子任务完成率 | 平均物理步数 | 平均单局墙钟（s） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines = [
        "# RoboArchitect + SmolVLA 在 RoboCerebra 上的完整测评",
        "",
        "使用作者公开的场景留出划分，覆盖六种条件下的共 60 个 case。偶数编号的 300 局用于演化，"
        "奇数编号的 300 局分别评测原始控制器和最终控制器。"
        " [论文 §4.1](https://arxiv.org/html/2610.42141v1#S4.SS1) · "
        "[本次划分](provenance/official-scene-split.json)",
        "",
        f"本地使用冻结的 RoboCerebra 微调 SmolVLA。Claude Code 通过 "
        f"{experiment['coding_model']} 演化控制代码，预算为 {experiment['iterations']} 轮。"
        f"最终选择 {final_iteration}，SHA-256 为 {digest}。"
        " [最终控制器](final/harness/harness.py) · [运行配置](experiment.json)",
        "",
        "## 总体结果",
        "",
        "各指标按「原始 SmolVLA / 本地演化后」的顺序显示。成功率先在 case 内平均，再对 case 和条件等权平均。"
        "子任务完成率取评测器计入的已完成子任务比例。单局墙钟包括模拟器启动、推理、仿真步进和录像编码。"
        f"原始和演化后分别记录了 {initial_errors} 和 {final_errors} 局运行错误。"
        "官方成功率将这些局计为失败，其余列按有记录的正常终止局计算。",
        "",
        *columns,
        paired_row("全部 60 个 case", list(starting.values()), list(final.values())),
        "",
        f"按同一 case 和同一试次配对，有 {gains} 局由失败转为成功，有 {losses} 局由成功转为失败。"
        "论文表 1 的同协议结果为 20.0% 到 49.3%，作者使用 Claude Opus 5 演化控制器。"
        " [论文表 1](https://arxiv.org/html/2610.42141v1#S4.T1) · [官方评分输出](held_out/comparison.json)",
        "",
        "## 六种评测条件",
        "",
        *columns,
    ]
    conditions = sorted({item.condition for item in starting.values()})
    for condition in conditions:
        keys = [key for key, episode in starting.items() if episode.condition == condition]
        lines.append(paired_row(condition, [starting[key] for key in keys], [final[key] for key in keys]))

    lines.extend(["", "## 逐 case 结果", "", *columns])
    for condition in conditions:
        for i in range(1, 11):
            case = f"case{i}"
            keys = [key for key, episode in starting.items() if (episode.condition, episode.case) == (condition, case)]
            lines.append(paired_row(f"{condition} / {case}", [starting[key] for key in keys], [final[key] for key in keys]))

    lines.extend([
        "", "## 控制器演化", "",
        "| 轮次 | 优化集整局成功率 | 接受 | 运行错误数 | 本轮运行时间（s） |",
        "| --- | ---: | --- | ---: | ---: |",
    ])
    with (root / "scores.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            score = row["score"]
            score_text = f"{float(score):.2%}" if score != "failed" else "运行失败"
            lines.append(
                f"| {row['iteration']} | {score_text} | {row['accepted'] or '—'} | "
                f"{row['errored_episodes'] or '—'} | {row['seconds'] or '—'} |"
            )
    lines.extend([
        "",
        "每局保存原始判定、双视角录像、逐步轨迹和官方附加指标。"
        " [原始策略轨迹](held_out/starting/evaluation/episodes) · "
        "[最终控制器轨迹](held_out/final/evaluation/episodes) · "
        "[演化轨迹和各版控制器](iterations)",
        "",
    ])
    (root / "结果.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    write_report(parser.parse_args().run)
