"""Run matched LIBERO-PRO Long episodes and preserve the official verdicts."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import multiprocessing
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from time import monotonic

from benchmark.libero.observation import build_roboagent_observation
from benchmark.robomemarena.scripts.roboagent_eval import (
    _create_planner,
    _create_planner_stream_options,
)
from dotenv import load_dotenv
from numpy import allclose
from openai import AsyncOpenAI

from roboagent.observer.types import ObservationEvent

from . import MAEX_VERSION
from .executive import Executive, Limits
from .executor import Executor
from .libero_executive import LIBERO_VERIFY_PROMPT, NATIVE_FRACTION, STALL_STEPS, LiberoExecutive
from .libero_pro import (
    CHUNK_SIZE,
    CONTROL_HZ,
    SUITES,
    WARMUP_STEPS,
    WORKSPACE,
    Case,
    LiberoPi05,
    LiberoProEnvironment,
    LiberoProRobot,
    PolicyBatcher,
    list_cases,
)
from .libero_routing import EVAL_SEEDS, ROUTES
from .memory import ProcedureLibrary, ProcedureTemplate
from .models import Observer, Planner
from .run_eval import write_json
from .schema import Facet, Predicate

METHODS = ("pi05", "memspec")
DEFAULT_PROCEDURES = Path(__file__).with_name("procedures.json")
LIBERO_PLAN_PROMPT = """You plan a simulated tabletop robot's manipulation goals from
the supplied benchmark instruction and two camera views. Return the ordered goals using
the supplied tool. Keep the named targets, visual attributes, spatial relations and
requested order. When the task is a conjunction, preserve every requested result.
Represent the requested placement of each object as one placed goal. Use a complete
transfer instruction naming that object and its destination, such as 'put the white mug
on the left plate'. Include a held goal only when the task itself ends with holding
the object. Do not split a transfer into grasp and release commands. Use a concrete
region description such as 'to the right of the plate' where needed.
Preserve the order of explicitly requested effects, even when joined by 'and'.
An activated appliance can precede a transfer. For a fixture that must be turned on,
use activated with the fixture name and a direct turning-on command. Open a closed
compartment before a transfer inside it, and retain any requested closure after it.
If the opening is already visibly accessible, omit the access step.
Use one directly executable English instruction per goal. Leave drawer_selection null.
Ground the plan in the given task and views. Use no unseen locations, demonstrations
or benchmark labels."""

LIBERO_ATOMIC_PLAN_PROMPT = """You plan a simulated tabletop robot's manipulation goals from
the supplied benchmark instruction and two camera views. Return the ordered goals using
the supplied tool. Keep the named targets, visual attributes, spatial relations and
requested order. When the task is a conjunction, preserve every requested result.
Use held for lifting a named object, then placed for releasing it at the requested region.
Use separate steps for the opening needed for access and for any requested closure.
For a stove that needs to be on, use activated with the stove as target and
a direct turning-on instruction. Other registered predicates are opened, closed and poured.
Use one directly executable English instruction per step. For placement keep explicit
container names or spatial descriptions, such as 'to the right of the plate', and reuse
the same object name used for that pickup. If a container is initially visibly open and
accessible, no opening goal is needed. Leave drawer_selection null. Ground the plan in
the given task and views. Use no unseen locations, demonstrations or benchmark labels."""


@dataclass(frozen=True)
class Settings:
    max_steps: int
    wall_seconds: float
    planner_model: str
    observer_model: str

    def limits(self) -> Limits:
        return Limits(
            max_steps=self.max_steps, wall_seconds=self.wall_seconds, observer_calls=60,
            verify_stride=25, timesteps=4, completion_wait_steps=20,
        )


def write_atomic(path: Path, data: object) -> None:
    pending = path.with_suffix(".pending")
    write_json(pending, data)
    pending.replace(path)


def procedure_library(route: str) -> ProcedureLibrary:
    base = ProcedureLibrary.load(DEFAULT_PROCEDURES)
    activation = ProcedureTemplate(
        evidence=(Facet.IDENTITY, Facet.EFFECT), recoveries=("retry", "retreat"),
        focus="Confirm the named stove is on using a visibly glowing burner or an unambiguous switch state. "
              "Contact with the knob alone is insufficient.",
    )
    templates = {**base.templates, Predicate.ACTIVATED: activation}
    if route == "native":
        templates[Predicate.PLACED] = ProcedureTemplate(
            evidence=(Facet.IDENTITY, Facet.DESTINATION, Facet.SUPPORTED), recoveries=("retry", "retreat"),
            focus="Check the named object's settled position relative to the exact destination.",
        )
    return base.model_copy(update={"version": f"libero-pro-long-{route}", "templates": templates})


async def run_bare(environment: LiberoProEnvironment, policy: LiberoPi05, settings: Settings) -> dict:
    environment.reset(seed=environment.case.seed)
    deadline = environment.started + settings.wall_seconds
    try:
        async with asyncio.timeout_at(deadline):
            while not environment.done:
                for action in await policy.infer(environment.case.instruction):
                    began = monotonic()
                    outcome = environment.step(action)
                    if outcome.done:
                        break
                    await asyncio.sleep(max(0.0, 1 / CONTROL_HZ - (monotonic() - began)))
    except TimeoutError:
        if monotonic() < deadline:
            raise
        return {"status": "timeout", "summary": "Episode wall-clock budget reached"}
    return {
        "status": "success" if environment.success else "failure",
        "summary": "Benchmark confirmed completion" if environment.success else "Physical step limit reached",
    }


async def run_memspec(
    environment: LiberoProEnvironment, policy: LiberoPi05, observer_url: str, settings: Settings, route: str,
) -> dict:
    robot = LiberoProRobot(environment, build_roboagent_observation)
    observation = await robot.reset(seed=environment.case.seed)
    if environment.success:
        return {"status": "success", "summary": "Benchmark already satisfied after reset"}
    instruction = environment.case.instruction
    model, stream = _create_planner("deepseek", settings.planner_model, instruction)
    options = _create_planner_stream_options("deepseek", max_retries=3, max_retry_delay_ms=5_000)
    plan_prompt = LIBERO_PLAN_PROMPT if route == "native" else LIBERO_ATOMIC_PLAN_PROMPT
    planner = Planner(model, stream, options, 60, plan_prompt=plan_prompt, use_checkpoint_reference=False)
    first = ObservationEvent(0, monotonic(), observation)
    async with AsyncOpenAI(base_url=observer_url, api_key="EMPTY", timeout=35, max_retries=0) as client:
        executor = Executor(robot, policy, first, WORKSPACE, CONTROL_HZ)
        if route == "native":
            observer = Observer(client, settings.observer_model, system_prompt=LIBERO_VERIFY_PROMPT)
            agent = LiberoExecutive(planner, observer, executor, procedure_library(route), settings.limits())
        else:
            observer = Observer(client, settings.observer_model)
            agent = Executive(planner, observer, executor, procedure_library(route), settings.limits())
        agent.log("control_route_selected", route=route)
        return asdict(await agent.run(instruction))


def run_episode(
    method: str, case: Case, root: Path, settings: Settings,
    policy_endpoint: str, policy_port: int, observer_url: str, route: str,
) -> dict:
    folder = root / "runs" / case.label / method
    folder.mkdir(parents=True, exist_ok=True)
    # Give infrastructure retries their own raw traces.
    attempt = 1
    while (folder / f"attempt{attempt}").exists():
        attempt += 1
    folder = folder / f"attempt{attempt}"
    folder.mkdir()
    render_device = int(os.environ["MUJOCO_EGL_DEVICE_ID"])
    env = LiberoProEnvironment(case, settings.max_steps, folder, render_device)
    policy = LiberoPi05(policy_endpoint, env)
    reset_begin = monotonic()
    try:
        if method == "pi05":
            episode = asyncio.run(run_bare(env, policy, settings))
        else:
            episode = asyncio.run(run_memspec(env, policy, observer_url, settings, route))
    except Exception as error:
        episode = {"status": "error", "summary": f"{type(error).__name__}: {error}"}
    finally:
        finished = monotonic()
        env.close()
    row = {
        **asdict(case), "method": method, "success": env.success,
        "memspec_route": route if method == "memspec" else None,
        "valid": env.started > 0 and episode["status"] != "error",
        "steps": env.steps, "seconds": round(finished - env.started, 6) if env.started else None,
        "reset_seconds": round((env.started or finished) - reset_begin, 6),
        "vla_calls": len(policy.calls), "terminal_status": episode["status"],
        "terminal_reason": episode["summary"], "initial_sha256": env.initial_sha256,
        "initial_views_sha256": env.initial_views_sha256,
        "settled_state": env.settled_state,
        "trace": str((folder / "trace.json").relative_to(root)),
    }
    write_atomic(folder / "trace.json", {
        "evaluation": row, "episode": episode, "policy_calls": policy.calls,
        "services": {"pi05_backend_port": policy_port,
                     "observer": observer_url if method == "memspec" else None},
        "render_device": render_device,
    })
    write_atomic(folder.parent / "result.json", row)
    return row


def read_results(root: Path) -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "runs").glob("*/*/*/*/result.json"))
    ]


def paired_rows(rows: list[dict]) -> list[tuple[dict, dict]]:
    by_case = {(row["suite"], row["task"], row["seed"], row["method"]): row for row in rows if row["valid"]}
    pairs = []
    for key, bare in by_case.items():
        if key[-1] != "pi05":
            continue
        agent = by_case.get((*key[:3], "memspec"))
        if (
            agent
            and bare["initial_sha256"] == agent["initial_sha256"]
            and len(bare.get("settled_state", ())) == len(agent.get("settled_state", ()))
            and allclose(bare.get("settled_state", ()), agent.get("settled_state", ()), atol=1e-8, rtol=0)
        ):
            pairs.append((bare, agent))
    return pairs


def score(pairs: list[tuple[dict, dict]], method_index: int) -> str:
    successes = sum(pair[method_index]["success"] for pair in pairs)
    return f"{successes}/{len(pairs)} ({100 * successes / len(pairs):.1f}%)" if pairs else "—"


def update_report(root: Path, cases: list[Case], rows: list[dict], methods: tuple[str, ...], *, pilot: bool) -> None:
    pairs = paired_rows(rows)
    with (root / ".episodes.pending").open("w", encoding="utf-8", newline="") as stream:
        if rows:
            columns = [key for key in rows[0] if key != "settled_state"]
            writer = csv.DictWriter(stream, columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: (
                row["suite"], row["task"], row["seed"], row["method"],
            )))
    (root / ".episodes.pending").replace(root / "episodes.csv")
    evidence = "闭环验证" if pilot else "正式评测"
    if len(methods) == 1:
        valid = [r for r in rows if r["valid"]]
        lines = [
            f"# LIBERO-PRO Long {methods[0]} {evidence}", "",
            f"已回报 {len(rows)}/{len(cases)} 局，其中 {len(valid)} 局有有效官方判分。", "",
            "| 范围 | 已完成 / 计划 | 成功数 | SR | 平均步数 | 平均墙钟秒 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in ("全部", *SUITES):
            count = sum(name == "全部" or c.suite == name for c in cases)
            selected = [r for r in valid if name == "全部" or r["suite"] == name]
            if not selected:
                lines.append(f"| {name} | 0/{count} | — | — | — | — |")
                continue
            successes = sum(r["success"] for r in selected)
            steps = mean(r["steps"] for r in selected)
            seconds = mean(r["seconds"] for r in selected)
            lines.append(
                f"| {name} | {len(selected)}/{count} | {successes} | {100 * successes / len(selected):.1f}% | "
                f"{steps:.1f} | {seconds:.1f} |"
            )
        lines.extend(["", "逐局结果、终止原因和原始轨迹见 [episodes.csv](episodes.csv)。", ""])
        (root / ".结果.pending").write_text("\n".join(lines), encoding="utf-8")
        (root / ".结果.pending").replace(root / "结果.md")
        return
    lines = [
        f"# LIBERO-PRO Long {evidence}", "",
        f"已回报 {len(rows)}/{2 * len(cases)} 局。两种方法均有有效官方结果，且源初态一致、稳定后物理状态通过校验的用例有 "
        f"{len(pairs)}/{len(cases)} 个。以下统计使用这些配对用例。", "",
        "| 范围 | 已配对 / 计划 | 裸 π₀.₅ SR | MemSpec SR | 差值（百分点） | 平均物理步 裸 / MemSpec | 平均墙钟秒 裸 / MemSpec |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    scopes = {"全部": cases, **{suite: [c for c in cases if c.suite == suite] for suite in SUITES}}
    for label, group in scopes.items():
        subset = [p for p in pairs if label == "全部" or p[0]["suite"] == label]
        delta = 100 * mean(b["success"] - a["success"] for a, b in subset) if subset else None
        change = f"{delta:+.1f}" if delta is not None else "—"
        length = " / ".join(f"{mean(pair[i]['steps'] for pair in subset):.1f}" for i in (0, 1)) if subset else "—"
        wall = " / ".join(f"{mean(pair[i]['seconds'] for pair in subset):.1f}" for i in (0, 1)) if subset else "—"
        lines.append(
            f"| {label} | {len(subset)}/{len(group)} | {score(subset, 0)} | {score(subset, 1)} | "
            f"{change} | {length} | {wall} |"
        )
    if pairs:
        gained = sum(not a["success"] and b["success"] for a, b in pairs)
        lost = sum(a["success"] and not b["success"] for a, b in pairs)
        lines.extend(["", f"仅 MemSpec 成功 {gained} 局，只有裸 π₀.₅ 成功 {lost} 局。"])
    if invalid := [row for row in rows if not row["valid"]]:
        lines.extend(["", f"待复核的无效回合有 {len(invalid)} 局。"])
        for reason, count in Counter(row["terminal_reason"][:180] for row in invalid).most_common(5):
            lines.append(f"- {count} 局 · {reason}")
    lines.extend([
        "", "## 逐任务", "",
        "| Suite | Task | 任务指令 | 裸 π₀.₅ | MemSpec |",
        "| --- | ---: | --- | ---: | ---: |",
    ])
    tasks = {(case.suite, case.task): case.instruction for case in cases}
    for (suite, task), instruction in tasks.items():
        subset = [p for p in pairs if p[0]["suite"] == suite and p[0]["task"] == task]
        lines.append(f"| {suite} | {task} | {instruction} | {score(subset, 0)} | {score(subset, 1)} |")
    lines.extend([
        "", "每局物理步和墙钟、终止原因及轨迹索引见 [episodes.csv](episodes.csv)。轨迹中的动作、"
        "实测本体状态和双视角录像来自执行现场。", "",
    ])
    pending = root / ".结果.pending"
    pending.write_text("\n".join(lines), encoding="utf-8")
    pending.replace(root / "结果.md")


def assign_renderer(devices) -> None:
    """Keep each worker on one EGL display for its lifetime."""
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(devices.get())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Pilot case, e.g. long-task:0:1")
    parser.add_argument("--seeds", type=int, nargs="+", default=EVAL_SEEDS)
    parser.add_argument("--only", choices=METHODS)
    routing = parser.add_mutually_exclusive_group()
    routing.add_argument("--strategy", choices=ROUTES)
    routing.add_argument("--route-memory", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=520)
    parser.add_argument("--wall-seconds", type=float, default=900)
    parser.add_argument("--planner-model", default="deepseek-flash")
    parser.add_argument("--observer-model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--policy-ports", type=int, nargs="+", default=(8270, 8272, 8276, 8277))
    parser.add_argument("--policy-batch-size", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--observer-ports", type=int, nargs="+", default=(8263, 8264, 8265, 8266))
    parser.add_argument("--render-devices", type=int, nargs="+", default=(2, 6))
    args = parser.parse_args()
    if min(args.workers, args.max_steps, args.wall_seconds) <= 0:
        parser.error("Worker and episode budgets must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Each seed must occur once")
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    settings = Settings(args.max_steps, args.wall_seconds, args.planner_model, args.observer_model)
    cases = list_cases(tuple(args.seeds))
    methods = (args.only,) if args.only else METHODS
    pilot = bool(args.case) or tuple(args.seeds) != EVAL_SEEDS
    strategy = args.strategy or "native"
    task_routes = {}
    memory = None
    if args.route_memory is not None:
        memory = json.loads(args.route_memory.read_text(encoding="utf-8"))
        if memory["version"] != 1 or memory["default_route"] != "native":
            raise ValueError("Unexpected route memory format")
        if set(memory["development_seeds"]).intersection(args.seeds):
            raise ValueError("Scored seeds overlap with route memory development seeds")
        for entry in memory["entries"]:
            key = entry["suite"], entry["task"], entry["instruction"]
            if key in task_routes or entry["route"] not in ROUTES:
                raise ValueError(f"Invalid route memory entry for {key}")
            task_routes[key] = entry["route"]
    if args.case:
        requested = set(args.case)
        cases = [c for c in cases if f"{c.suite}:{c.task}:{c.seed}" in requested]
        if len(cases) != len(requested):
            parser.error("An unknown pilot case was requested")
    config = {
        "benchmark": "LIBERO-PRO Long", "memspec_version": MAEX_VERSION,
        "initial_state_check": {"source": "sha256", "settled_absolute_tolerance": 1e-8},
        "checkpoint": "RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT",
        "methods": list(methods), "settings": asdict(settings), "memspec_limits": asdict(settings.limits()),
        "memspec_adapter": {"version": "v02", "strategy": strategy, "route_memory": memory,
                            "native_fraction": NATIVE_FRACTION, "native_stall_steps": STALL_STEPS},
        "control_hz": CONTROL_HZ, "prefix": CHUNK_SIZE, "warmup_steps": WARMUP_STEPS,
        "policy_batch_size": args.policy_batch_size,
        "scheduler": {"workers": args.workers, "policy_ports": list(args.policy_ports),
                      "observer_ports": list(args.observer_ports), "render_devices": list(args.render_devices)},
        "cases": [asdict(case) for case in cases],
    }
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != config:
        raise ValueError("This output directory already belongs to a different experiment protocol")
    write_atomic(manifest, config)
    rows = {(r["suite"], r["task"], r["seed"], r["method"]): r for r in read_results(root)}
    update_report(root, cases, list(rows.values()), methods, pilot=pilot)
    with ExitStack() as stack:
        policy_endpoints = {
            port: stack.enter_context(PolicyBatcher(port, args.policy_batch_size)).endpoint
            for port in args.policy_ports
        }
        context = multiprocessing.get_context("spawn")
        devices = context.Queue()
        for index in range(args.workers):
            devices.put(args.render_devices[index % len(args.render_devices)])
        stack.callback(devices.close)
        workers = stack.enter_context(ProcessPoolExecutor(
            max_workers=args.workers, mp_context=context, initializer=assign_renderer, initargs=(devices,),
        ))
        futures = {}
        for index, case in enumerate(cases):
            vla = args.policy_ports[index % len(args.policy_ports)]
            observer = args.observer_ports[index % len(args.observer_ports)]
            route = task_routes.get((case.suite, case.task, case.instruction), strategy)
            for method in methods:
                old_result = rows.get((case.suite, case.task, case.seed, method))
                if old_result and old_result["valid"]:
                    continue
                future = workers.submit(
                    run_episode, method, case, root, settings,
                    policy_endpoints[vla], vla, f"http://127.0.0.1:{observer}/v1", route,
                )
                futures[future] = case.label, method
        for ordinal, future in enumerate(as_completed(futures), 1):
            label, method = futures[future]
            row = future.result()
            print(
                f"{ordinal}/{len(futures)} {label} {method} pass={int(row['success'])} "
                f"{row['steps']} steps {row['seconds']} s | {row['terminal_reason']}", flush=True,
            )
            rows[(row["suite"], row["task"], row["seed"], row["method"])] = row
            update_report(root, cases, list(rows.values()), methods, pilot=pilot)
    error_count = sum(not row["valid"] for row in rows.values())
    if error_count:
        raise SystemExit(f"{error_count} episodes still require infrastructure review")


if __name__ == "__main__":
    main()
