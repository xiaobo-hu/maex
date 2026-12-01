"""按共享口径运行 GAMMA 的 RoboMemArena 回合并保存评分和时序。"""

import argparse
import json
import os
from collections import deque
from contextlib import ExitStack, suppress
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

import numpy as np
from benchmark.libero._vendor.openpi_client import msgpack_numpy
from benchmark.robomemarena.baselines.volo_eval import EpisodeClock
from benchmark.robomemarena.client.artifacts import write_official_artifacts
from benchmark.robomemarena.client.observation import build_roboagent_observation
from benchmark.robomemarena.client.remote_env import RemoteRoboMemArenaEnv
from benchmark.robomemarena.client.video_recording import RoboMemArenaVideoRecorder
from benchmark.robomemarena.config import RoboMemArenaConfig
from benchmark.robomemarena.preprocessing import build_policy_input
from openai import OpenAI
from rma_gamma_provider import _b64
from websockets.sync.client import connect

from roboagent.prompts.robomemarena import task_primitive_reference

HTTP = build_opener(ProxyHandler({}))
PLAN_PROMPT = (
    "Decompose the robot task into an ordered plan of atomic executable instructions based on the task, "
    "the two initial camera views, and the optional checkpoint vocabulary. Preserve every object, destination, "
    "sequence, condition, and repetition in the task. Use short instructions beginning with pick, place, put, "
    "pour, open, or close, so a mechanical progress verifier can interpret them. Use the checkpoint labels when "
    "they correctly describe the task and retain distinct repeated pours. A pick and a place are separate steps. "
    "Return only a JSON object with a steps array of nonempty strings. Do not add actions irrelevant to the task."
)
VERBS = {"pick", "place", "put", "pour", "open", "close"}


class PlanError(ValueError):
    """Planner 输出在约定格式修复次数内仍不可执行。"""


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def journal(path, event, **data):
    entry = {"event": event, "at": monotonic(), **data}
    with path.open("a") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def plan_episode(client, instruction, images, clock, config, run_dir):
    """用共享初始观测和静态原语参考生成每局的结构化计划。"""
    budgets = config["budgets"]
    model = config["planner"]["id"]
    reference = task_primitive_reference(instruction)
    content = [{"type": "text", "text": instruction + ("\n\n" + reference if reference else "")}]
    for image in images:
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64(image)}})
    messages = [{"role": "system", "content": PLAN_PROMPT}, {"role": "user", "content": content}]
    reason = ""
    for call in range(1, budgets["planner_calls"] + 1):
        timeout = min(clock.remaining(), budgets["planner_timeout_s"])
        journal(run_dir / "requests.jsonl", "planner_start", call=call, model=model)
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, temperature=0, max_tokens=budgets["planner_tokens"],
                extra_body={"thinking": {"type": "disabled"}}, response_format={"type": "json_object"},
                timeout=timeout,
            )
        finally:
            journal(run_dir / "requests.jsonl", "planner_end", call=call, model=model)
        choice = response.choices[0]
        raw = choice.message.content or ""
        journal(run_dir / "planner.jsonl", "response", call=call, task=instruction, reference=reference,
                response=raw, model=response.model, finish_reason=choice.finish_reason,
                usage=response.usage.model_dump() if response.usage else None)
        try:
            result = json.loads(raw)["steps"]
            if not isinstance(result, list) or not 1 <= len(result) <= 26 or not all(
                isinstance(step, str) and step.strip().lower().partition(" ")[0] in VERBS for step in result
            ):
                raise ValueError("steps must be a list of GAMMA's supported manipulation primitives")
            return [step.strip().lower().rstrip(".") for step in result]
        except (KeyError, ValueError, TypeError) as error:
            reason = str(error)
            messages = messages[:2] + [{"role": "user", "content": (
                "The previous response did not contain a supported steps array. Follow the JSON format and "
                "begin each primitive with pick, place, put, pour, open, or close."
            )}]
    raise PlanError(reason)


def gamma_call(port, path, payload, timeout):
    request = Request(f"http://127.0.0.1:{port}/{path}", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with HTTP.open(request, timeout=timeout) as response:
        return json.load(response)


def rollout(env, socket, planner, config, args, recorder, clock, identity):
    """沿用 GAMMA 的十步 tick 与三帧窗口，动作由共享 π₀.₅ 执行。"""
    raw = env.reset()
    clock.first_observation_at = monotonic()
    request_log = args.run_dir / "requests.jsonl"
    trace = args.run_dir / "trace.jsonl"
    journal(trace, "first_observation", task=args.task, seed=args.seed)
    recorder.publish(build_roboagent_observation(raw))
    observation = build_policy_input(raw, "")
    plan = plan_episode(planner, env.task_description,
                        [observation["observation/image"], observation["observation/wrist_image"]],
                        clock, config, args.run_dir)
    write_json(args.run_dir / "plan.json", {"instruction": env.task_description, "subgoals": plan})
    gamma_call(args.gamma_port, "reset", {
        **identity, "task_id": args.task, "ep": args.seed, "run_dir": str(args.run_dir),
        "instruction": env.task_description, "plan": plan,
    }, min(10, clock.remaining()))
    states = []
    frames = deque(maxlen=11)
    packer = msgpack_numpy.Packer()
    steps, call = 0, 0
    tick_steps = config["gamma"]["tick_steps"]
    max_prefix = config["budgets"]["action_prefix"]
    policy_timeout = config["budgets"]["policy_timeout_s"]
    gamma_timeout = config["budgets"].get("gamma_rpc_timeout_s", float("inf"))
    while steps < args.max_steps:
        offsets = sorted({0, max(0, len(frames) - 6), len(frames) - 1}) if frames else []
        if frames:
            indices = [offsets[0]] * (3 - len(offsets)) + offsets
            selected = [frames[index] for index in indices]
            decision = gamma_call(args.gamma_port, "tick", {
                **identity, "frames": [_b64(image) for image, _ in selected],
                "offsets": [0, 5, 10], "frame_states": [state for _, state in selected],
                "states": states, "step": steps + 1,
            }, min(gamma_timeout, clock.remaining()))
        else:
            image = observation["observation/image"]
            state = observation["observation/state"].tolist()
            frames.append((image, state))
            decision = gamma_call(args.gamma_port, "tick", {
                **identity, "frames": [_b64(image)] * 3, "offsets": [0, 5, 10],
                "frame_states": [state] * 3, "states": [state], "step": 1,
            }, min(gamma_timeout, clock.remaining()))
        states.clear()
        subgoal = decision["subgoal"]
        observation["prompt"] = subgoal
        clock.remaining()
        socket.send(packer.pack(observation))
        call += 1
        journal(request_log, "vla_sent", call=call, step=steps, prompt=subgoal)
        wire = socket.recv(timeout=min(policy_timeout, clock.remaining()))
        journal(request_log, "vla_end", call=call)
        if isinstance(wire, str):
            raise RuntimeError("OpenPI returned a server error")
        actions = np.asarray(msgpack_numpy.unpackb(wire)["actions"])
        if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) == 0 or not np.isfinite(actions).all():
            raise ValueError("OpenPI actions must be nonempty finite [N, 7]")
        prefix = actions[:min(tick_steps, max_prefix, args.max_steps - steps)]
        journal(trace, "action_chunk", step=steps, actions=prefix.tolist(), subgoal=subgoal,
                subgoal_index=decision["j"], verdicts=decision["verdicts"])
        for action in prefix:
            result = clock.step(env, action)
            steps += 1
            observation = build_policy_input(result.observation, "")
            recorder.publish(build_roboagent_observation(result.observation))
            state = observation["observation/state"].tolist()
            frames.append((observation["observation/image"], state))
            states.append(state)
            if result.done:
                return "environment_done"
    return "physical_budget"


def main():
    """保存正式时间边界、官方评分、轨迹与逐步双视角视频。"""
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("task", "seed", "env-port", "gamma-port", "policy-port", "max-steps"):
        parser.add_argument("--" + field, type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.experiment.read_text())
    budgets = config["budgets"]
    wall_seconds = budgets["wall_seconds"]
    clock = EpisodeClock(wall_seconds if wall_seconds is not None else float("inf"), budgets["control_hz"])
    recorder = RoboMemArenaVideoRecorder(args.run_dir / "videos", task_id=args.task, fps=budgets["video_fps"])
    identity = {"lane": args.env_port, "id": uuid4().hex}
    write_json(args.run_dir / "run_config.json", {**vars(args), "method": config["method"],
               "planner": config["planner"]["id"], "writer": config["observer"]["id"],
               "policy": config["policy"]["id"], "budget": budgets, "gamma": config["gamma"]})
    environment = None
    outcome = "infrastructure_error"
    error = None
    result = None
    resources = ExitStack()
    try:
        policy = resources.enter_context(connect(
            f"ws://127.0.0.1:{args.policy_port}", compression=None, max_size=None, open_timeout=60,
            additional_headers={"X-MAEX-Task": str(args.task), "X-MAEX-Episode-Seed": str(args.seed)},
        ))
        metadata = msgpack_numpy.unpackb(policy.recv(timeout=60))
        if metadata.get("maex_episode_rng") != config["policy"]["rng"]:
            raise ValueError("π0.5 service does not advertise episode RNG")
        write_json(args.run_dir / "policy_metadata.json", metadata)
        planner = resources.enter_context(OpenAI(base_url=config["planner"]["base_url"],
                                                      api_key=os.environ["LLM_API_KEY"], max_retries=0))
        environment = RemoteRoboMemArenaEnv(
            RoboMemArenaConfig(task_id=args.task, seed=args.seed, max_steps=args.max_steps), port=args.env_port,
            rpc_timeout=budgets.get("simulator_rpc_timeout_s"),
        )
        resources.callback(environment.close)
        outcome = rollout(environment, policy, planner, config, args, recorder, clock, identity)
    except PlanError as exc:
        outcome, error = "invalid_plan", str(exc)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if (wall_seconds is not None and clock.first_observation_at is not None
                and monotonic() >= clock.first_observation_at + wall_seconds):
            outcome = "wall_budget"
    finally:
        terminated_at = monotonic()
        try:
            if clock.first_observation_at is not None:
                result = dict(environment.metrics())
                write_official_artifacts(args.run_dir, task_id=args.task, seed=args.seed,
                                         prompt=environment.task_description, evaluation=result,
                                         video_dir=args.run_dir / "videos")
            if (args.run_dir / "gamma_ticks.jsonl").exists():
                with suppress(OSError, ValueError):
                    gamma_call(args.gamma_port, "end", {**identity, "success": bool(result and result["TSR"])}, 10)
        finally:
            try:
                recorder.close(success=bool(result and result["TSR"]))
            finally:
                resources.close()
    if result is None or outcome == "infrastructure_error":
        print(f"GAMMA infrastructure failure: {error}", flush=True)
        return 1
    status = "timeout" if outcome == "wall_budget" else "success" if result["TSR"] else "failure"
    journal(args.run_dir / "trace.jsonl", "terminate", reason=outcome, error=error)
    events = [json.loads(line) for line in (args.run_dir / "requests.jsonl").read_text().splitlines()]
    trace = [json.loads(line) for line in (args.run_dir / "trace.jsonl").read_text().splitlines()]
    write_json(args.run_dir / "trace.json", {
        "episode": {"status": status, "summary": outcome, "details": {"journal": trace}},
        "evaluation": result,
        "timing": {"first_observation_at": clock.first_observation_at, "terminated_at": terminated_at,
                   "vla_sent_at": [entry["at"] for entry in events if entry["event"] == "vla_sent"]},
    })
    print(json.dumps({"status": status, "reason": outcome, "error": error, "evaluation": result}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
