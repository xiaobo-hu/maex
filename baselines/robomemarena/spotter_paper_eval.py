"""Run Spotter's synchronous supervision loop on RoboMemArena."""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
from collections import deque
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image
from benchmark.libero._vendor.openpi_client import msgpack_numpy
from benchmark.robomemarena.baselines.volo_eval import EpisodeClock
from benchmark.robomemarena.client.artifacts import write_official_artifacts
from benchmark.robomemarena.client.observation import build_roboagent_observation
from benchmark.robomemarena.client.remote_env import RemoteRoboMemArenaEnv
from benchmark.robomemarena.client.video_recording import RoboMemArenaVideoRecorder
from benchmark.robomemarena.config import RoboMemArenaConfig
from benchmark.robomemarena.preprocessing import build_policy_input
from openai import APITimeoutError, OpenAI
from websockets.sync.client import connect

from recovery_explore.cli import memory_select, screener
from recovery_explore.primitives import RecoveryPrimitives

PLANNER_PROMPT = """You are Spotter, the high-level recovery planner supervising a Franka arm. The pi0.5
policy executes the full task on its own. Use the fixed-camera image (left) and wrist image (right),
recent chunk telemetry, and earlier intervention expectation as evidence. Briefly diagnose concrete
failures such as empty grasps, stalled progress, wrong destination or wrong sequence. Respect task
order and counts. Closed fingers alone are insufficient evidence for an empty grasp or a held object.
Let the policy proceed when it is making progress, including when it is retrying successfully.
Return a compact JSON object with verdict ("ok", "intervene", or "giveup"), diagnosis (one sentence),
and plan (empty except for intervene). For intervene also give expect (one observable success criterion).
After a repair segment, judge the expectation before handing back with ok or continuing with
another short repair. A verification window after hand-back is observe-only. Giveup ends manual
interventions and the policy continues. Use it only if the task state is beyond manual rescue.
Use up to 8 operations for a repair, each in one of these forms:
{"op":"gripper","state":"open"|"close"}
{"op":"nudge","dxyz":[dx,dy,dz],"gripper":"open"|"close"|"hold"}
{"op":"move_to","target":{"xyz":[x,y,z]},"gripper":"open"|"close"|"hold"}
{"op":"lift","dz":0.05,"gripper":"hold"}
{"op":"rotate","drot":[rx,ry,rz],"gripper":"hold"}
{"op":"retreat","to":"pre_grasp"|"takeover"}
{"op":"policy","chunks":1|2,"hold":true|false}
Translations are in world metres and limited to 6 cm per operation; wrist rotations to 0.35 rad.
A close command requires a later lift in the same plan. Pre-grasp retreats open the fingers.
The cameras are RGB only and world coordinates for objects are unavailable. Prefer short relative
corrections from visible evidence. Advice from other simulators is fallible. Never invent visual evidence.
"""


class EpisodeFinished(Exception):
    """An action reached the simulator or physics terminal condition."""


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")


def bound_vector(value, size, limit):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError("invalid motion vector")
    length = np.linalg.norm(vector)
    return vector * min(1, limit / length) if length else vector


def parse_verdict(raw):
    """Validate a complete repair before it can change the scene."""
    try:
        decision = json.loads(raw)
        verdict = decision["verdict"]
        plan = decision["plan"]
        if verdict in ("ok", "giveup") and not plan:
            return decision, []
        if verdict != "intervene" or not isinstance(plan, list) or not 1 <= len(plan) <= 8:
            raise ValueError("invalid verdict or plan")
        if not isinstance(decision["expect"], str) or not decision["expect"].strip():
            raise ValueError("missing observable expectation")
        operations = []
        needs_lift = False
        for item in plan:
            op = item["op"]
            grip = {"hold": "hold", "open": -1.0, "close": 1.0}[item.get("gripper", "hold")]
            if op == "gripper":
                args = ({"open": -1.0, "close": 1.0}[item["state"]],)
                grip = args[0]
            elif op == "nudge":
                args = (bound_vector(item["dxyz"], 3, 0.06), grip)
            elif op == "move_to":
                args = (bound_vector(item["target"]["xyz"], 3, 10), grip)
            elif op == "lift":
                args = (float(bound_vector([item["dz"]], 1, 0.06)[0]), grip)
            elif op == "rotate":
                args = (bound_vector(item["drot"], 3, 0.35), grip)
            elif op == "retreat" and item.get("to", "takeover") in ("takeover", "pre_grasp"):
                args = (item.get("to", "takeover"),)
                grip = -1.0 if args[0] == "pre_grasp" else grip
            elif op == "policy" and item.get("chunks", 1) in (1, 2):
                args = (int(item.get("chunks", 1)), item.get("hold") is True)
                grip = 1.0 if args[1] else grip
            else:
                raise ValueError("unsupported repair operation")
            if op == "lift" and args[0] > 0:
                needs_lift = False
            elif grip == 1.0:
                needs_lift = True
            operations.append((op, args))
        if needs_lift:
            raise ValueError("manual grasp without a subsequent lift")
        return decision, operations
    except (KeyError, ValueError, TypeError, OverflowError) as error:
        return {"verdict": "ok", "invalid_reply": str(error)}, []


def montage(payload):
    images = [payload["observation/image"], payload["observation/wrist_image"]]
    with BytesIO() as stream:
        Image.fromarray(np.concatenate(images, axis=1)).save(stream, format="JPEG", quality=85)
        return stream.getvalue()


class Episode:
    """Own the action port and record the observed state at every intervention."""

    def __init__(self, environment, policy, planner, recorder, config, args, log, requests):
        self.env = environment
        self.policy = policy
        self.planner = planner
        self.recorder = recorder
        self.config = config
        self.args = args
        self.log = log
        self.requests = requests
        self.budget = config["budgets"]
        self.clock = EpisodeClock(self.budget["wall_seconds"], self.budget["control_hz"])
        self.raw = None
        self.steps = self.vla_calls = self.planner_calls = self.screens = self.repairs = 0
        self.done = False
        self.rows = deque(maxlen=config["spotter"]["telemetry_chunks"])
        self.flags = deque(maxlen=4)
        self.judgements = deque(maxlen=4)
        self.pre_grasp = None
        self.last_grip = -1.0
        self.last_repair_at = -100
        self.miss_count = 0
        self.last_miss_at = -100
        self.empty_grasp = False
        self.gave_up = False
        self.expect = ""
        self.packer = msgpack_numpy.Packer()
        self.primitives = RecoveryPrimitives(self, action_dim=7)

    @property
    def eef_pos(self):
        return np.asarray(self.raw["robot0_eef_pos"], dtype=float).copy()

    @property
    def gripper_qpos(self):
        return np.asarray(self.raw["robot0_gripper_qpos"], dtype=float).copy()

    @property
    def width_mm(self):
        return 1000 * abs(np.diff(self.gripper_qpos)[0])

    def step(self, action):
        if self.done or self.steps >= self.args.max_steps:
            raise EpisodeFinished
        if action[6] > 0.5 and self.last_grip <= 0.5:
            self.pre_grasp = self.eef_pos
        result = self.clock.step(self.env, action)
        self.steps += 1
        self.raw, self.done = result.observation, result.done
        self.last_grip = float(action[6])
        self.recorder.publish(build_roboagent_observation(self.raw))
        self.log("step", step=self.steps, action=list(map(float, action)), eef=self.eef_pos.tolist(),
                 gripper=self.gripper_qpos.tolist())
        if self.done or self.steps >= self.args.max_steps:
            raise EpisodeFinished
        return result

    def policy_chunk(self, hold=False):
        self.clock.remaining()
        payload = build_policy_input(self.raw, self.env.task_description)
        self.policy.send(self.packer.pack(payload))
        self.vla_calls += 1
        self.requests("vla_sent", call=self.vla_calls, step=self.steps)
        try:
            wire = self.policy.recv(timeout=min(self.clock.remaining(), self.budget["policy_timeout_s"]))
        finally:
            self.requests("vla_end", call=self.vla_calls)
        if isinstance(wire, str):
            raise RuntimeError(f"OpenPI inference failed: {wire[:300]}")
        actions = np.asarray(msgpack_numpy.unpackb(wire)["actions"])
        if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError("OpenPI actions must be nonempty finite [N, 7]")
        start = self.steps
        positions = [self.eef_pos]
        self.requests("motion_start", source="policy", step=start)
        try:
            for action in actions[:self.budget["action_prefix"]]:
                action = action.copy()
                if hold:
                    action[6] = 1.0
                self.step(action)
                positions.append(self.eef_pos)
        finally:
            self.requests("motion_end", source="policy", step=self.steps)
            travel = sum(np.linalg.norm(end - begin) for begin, end in zip(positions, positions[1:]))
            xyz = " ".join(f"{value:.3f}" for value in self.eef_pos)
            self.rows.append(f"{self.vla_calls} {start + 1}-{self.steps} {self.last_grip:+.2f} "
                             f"{travel:.3f} {self.width_mm:.1f} [{xyz}]")

    def screen(self, image, telemetry, transport):
        prompt = ("PnP " if transport else "") + self.env.task_description
        self.screens += 1
        self.requests("screen_start", call=self.screens, step=self.steps)
        try:
            reply = screener.screen(image, telemetry, prompt, list(self.flags), retries=0,
                                    timeout=min(self.clock.remaining(), self.budget["observer_timeout_s"]))
        finally:
            self.requests("screen_end", call=self.screens)
        flag = reply["flag"] or reply["risk"] == -1
        confirmed = flag and (bool(self.flags and self.flags[-1])
                              or (reply["rule_hit"] and self.vla_calls - self.last_repair_at > 2))
        self.flags.append(flag)
        self.log("screen", step=self.steps, reply=reply, confirmed=confirmed, telemetry=telemetry)
        return confirmed, reply["why"]

    def judge(self, concern, transport, *, stage):
        self.clock.remaining()
        memory = subprocess.check_output(
            [sys.executable, str(Path(memory_select.__file__)), "--instruction", self.env.task_description,
             "--situation", concern + " " + self.expect, "--kind", "pnp" if transport else "mech",
             "--limit", "4", "--prim-slots", "1"],
            text=True, timeout=min(self.clock.remaining(), 5),
        ).strip()
        image = montage(build_policy_input(self.raw, ""))
        telemetry = "chunk steps close_cmd travel(m) width(mm) [world xyz(m)]\n" + "\n".join(self.rows)
        prompt = (f"Task: {self.env.task_description}\nCurrent physical step: {self.steps}/{self.args.max_steps}"
                  f"\nEnd-effector world xyz (m): {self.eef_pos.tolist()}"
                  f"\nCurrent gripper aperture (mm): {self.width_mm:.1f}"
                  f"\nPre-grasp retreat available: {self.pre_grasp is not None}"
                  f"\nScreener concern: {concern}\nPrior repair expectation: {self.expect or 'none'}"
                  f"\nRepairs used: {self.repairs}/{self.config['spotter']['max_interventions']}"
                  f"\nStage: {stage}\nRecent verdicts: {list(self.judgements)}"
                  f"\n{telemetry}\n{memory}")
        content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(image).decode(),
        }}]
        remaining = self.clock.remaining()
        self.planner_calls += 1
        call = self.planner_calls
        photo = self.args.run_dir / "planner_frames" / f"{call:02d}-step{self.steps:04d}.jpg"
        photo.parent.mkdir(exist_ok=True)
        photo.write_bytes(image)
        model = self.config["planner"]["id"]
        self.requests("planner_start", call=call, step=self.steps, model=model, blocking=True)
        try:
            response = self.planner.chat.completions.create(
                model=model, temperature=0, max_tokens=self.budget["planner_tokens"],
                extra_body={"thinking": {"type": "disabled"}}, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": PLANNER_PROMPT}, {"role": "user", "content": content}],
                timeout=min(remaining, self.budget["planner_timeout_s"]),
            )
        finally:
            self.requests("planner_end", call=call, model=model)
        choice = response.choices[0]
        raw = choice.message.content or ""
        verdict, operations = parse_verdict(raw)
        self.judgements.append((self.steps, verdict["verdict"], str(verdict.get("diagnosis", ""))[:160]))
        self.log("planner", step=self.steps, call=call, response=raw, verdict=verdict, prompt=prompt,
                 stage=stage, frame=str(photo.relative_to(self.args.run_dir)), returned_model=response.model,
                 finish=choice.finish_reason, usage=response.usage.model_dump() if response.usage else None)
        return verdict, operations

    def execute_segment(self, operations, takeover):
        for op, args in operations:
            if op == "policy":
                for _ in range(args[0]):
                    self.policy_chunk(hold=args[1])
                continue
            self.requests("motion_start", source=op, step=self.steps)
            try:
                if op == "gripper":
                    result = self.primitives.set_gripper(*args, steps=10)
                elif op == "nudge":
                    result = self.primitives.move_delta(*args, max_steps=8)
                elif op == "lift":
                    result = self.primitives.lift(*args, max_steps=8)
                elif op == "rotate":
                    result = self.primitives.rotate(*args, steps=8)
                elif op == "move_to":
                    target, grip = args
                    result = self.primitives.move_delta(bound_vector(target - self.eef_pos, 3, 0.06), grip, max_steps=8)
                elif op == "retreat":
                    use_pre_grasp = args[0] == "pre_grasp" and self.pre_grasp is not None
                    target = self.pre_grasp if use_pre_grasp else takeover
                    grip = -1.0 if use_pre_grasp else "hold"
                    result = self.primitives.move_delta(bound_vector(target - self.eef_pos, 3, 0.06), grip, max_steps=8)
                self.log("primitive", step=self.steps, op=op, result=result)
            finally:
                self.requests("motion_end", source=op, step=self.steps)

    def intervention(self, verdict, operations, transport):
        self.repairs += 1
        takeover = self.eef_pos
        self.primitives.invalidate_calibration()
        rounds = self.config["spotter"]["repair_rounds"]
        for segment in range(1, rounds + 1):
            self.expect = verdict["expect"][:240]
            self.log("repair_segment", step=self.steps, repair=self.repairs, segment=segment)
            self.execute_segment(operations, takeover)
            self.last_repair_at = self.vla_calls
            if self.planner_calls >= self.budget["planner_calls"]:
                return
            stage = "repair continuation" if segment < rounds else "last repair executed, observe-only"
            verdict, operations = self.judge("Assess the previous repair segment from the new observations.",
                                             transport, stage=stage)
            if verdict["verdict"] == "giveup":
                self.gave_up = True
            if not operations:
                return

    def may_intervene(self):
        settings = self.config["spotter"]
        if self.gave_up or self.repairs >= settings["max_interventions"]:
            return False
        if self.miss_count == 1 and self.vla_calls - self.last_miss_at < settings["miss_grace_windows"]:
            return False
        return bool(self.repairs or self.miss_count or
                    self.steps >= self.args.max_steps * settings["first_intervention_fraction"])

    def run(self):
        self.raw = self.env.reset()
        self.clock.first_observation_at = monotonic()
        self.log("first_observation", task=self.args.task, seed=self.args.seed, prompt=self.env.task_description)
        self.recorder.publish(build_roboagent_observation(self.raw))
        task = self.env.task_description.lower()
        transport = not re.search(r"\b(pour|open|close|turn|press|switch|push|rotate)\b", task)
        while True:
            self.policy_chunk()
            empty = transport and self.last_grip > 0.5 and self.width_mm < (4 if "mug" in task else 12)
            if empty and not self.empty_grasp:
                self.miss_count += 1
                self.last_miss_at = self.vla_calls
            self.empty_grasp = empty
            if self.planner_calls >= self.budget["planner_calls"]:
                continue
            verifying = bool(self.expect)
            if verifying:
                concern = "Verify the preceding intervention after a policy window."
            elif self.screens < self.budget["observer_calls"]:
                image = montage(build_policy_input(self.raw, ""))
                telemetry = "chunk steps close_cmd travel(m) width(mm) [world xyz(m)]\n" + "\n".join(self.rows)
                confirmed, concern = self.screen(image, telemetry, transport)
                if not confirmed:
                    continue
            else:
                continue
            permitted = not verifying and self.may_intervene()
            stage = "post-handback verification, observe-only" if verifying else (
                "supervision with recovery enabled" if permitted else "supervision, observe-only")
            verdict, operations = self.judge(concern, transport, stage=stage)
            self.expect = ""
            if verdict["verdict"] == "giveup" and permitted:
                self.gave_up = True
                self.log("planner_handback", step=self.steps, reason="giveup")
            if operations and permitted:
                self.intervention(verdict, operations, transport)


def make_journal(stream):
    def emit(event, **fields):
        stream.write(json.dumps({"event": event, "at": monotonic(), **fields}, ensure_ascii=False) + "\n")
        stream.flush()
    return emit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("task", "seed", "env-port", "policy-port", "observer-port", "max-steps"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.experiment.read_text())
    budget = config["budgets"]
    screener.MODEL = config["observer"]["id"]
    screener.THRESHOLD = config["spotter"]["risk_threshold"]
    write_json(args.run_dir / "run_config.json", {
        **vars(args), "method": config["method"], "planner": config["planner"]["id"],
        "observer": config["observer"]["id"], "policy": config["policy"]["id"], "budget": budget,
        "spotter": config["spotter"], "procedural_memory": config["procedural_memory"],
    })
    recorder = RoboMemArenaVideoRecorder(args.run_dir / "videos", task_id=args.task, fps=budget["video_fps"])
    score = None
    with ExitStack() as resources:
        resources.callback(lambda: recorder.close(success=bool(score and score["TSR"])))
        log = make_journal(resources.enter_context((args.run_dir / "trace.jsonl").open("w")))
        requests = make_journal(resources.enter_context((args.run_dir / "requests.jsonl").open("w")))
        policy = resources.enter_context(connect(
            f"ws://127.0.0.1:{args.policy_port}", compression=None, max_size=None, open_timeout=45,
            additional_headers={"X-MAEX-Task": str(args.task), "X-MAEX-Episode-Seed": str(args.seed)},
        ))
        metadata = msgpack_numpy.unpackb(policy.recv(timeout=45))
        if metadata.get("maex_episode_rng") != config["policy"]["rng"]:
            raise RuntimeError("Unexpected OpenPI model metadata")
        write_json(args.run_dir / "policy_metadata.json", metadata)
        planner = resources.enter_context(OpenAI(base_url=config["planner"]["base_url"],
                                                  api_key=os.environ["LLM_API_KEY"], max_retries=0))
        env = RemoteRoboMemArenaEnv(
            RoboMemArenaConfig(task_id=args.task, seed=args.seed, max_steps=args.max_steps),
            port=args.env_port, rpc_timeout=config["execution"]["simulator_rpc_timeout_s"],
        )
        resources.callback(env.close)
        episode = Episode(env, policy, planner, recorder, config, args, log, requests)
        try:
            outcome = episode.run()
        except EpisodeFinished:
            outcome = "environment_done" if episode.done else "physical_budget"
        except (TimeoutError, APITimeoutError, RuntimeError):
            if (episode.clock.first_observation_at is None or
                    monotonic() < episode.clock.first_observation_at + budget["wall_seconds"]):
                raise
            outcome = "wall_budget"
        stopped = monotonic()
        score = dict(env.metrics())
        write_official_artifacts(args.run_dir, task_id=args.task, seed=args.seed, prompt=env.task_description,
                                 evaluation=score, video_dir=args.run_dir / "videos")
        status = "timeout" if outcome == "wall_budget" else "success" if score["TSR"] else "failure"
        log("terminate", reason=outcome, status=status, step=episode.steps)
        events = [json.loads(line) for line in (args.run_dir / "requests.jsonl").read_text().splitlines()]
        write_json(args.run_dir / "trace.json", {
            "episode": {"status": status, "summary": outcome, "steps": episode.steps,
                        "screens": episode.screens, "repairs": episode.repairs,
                        "details": {"journal": [json.loads(line) for line in
                                                (args.run_dir / "trace.jsonl").read_text().splitlines()]}},
            "evaluation": score,
            "timing": {"first_observation_at": episode.clock.first_observation_at, "terminated_at": stopped,
                       "vla_sent_at": [event["at"] for event in events if event["event"] == "vla_sent"]},
        })
        print(json.dumps({"status": status, "reason": outcome, "evaluation": score}), flush=True)


if __name__ == "__main__":
    main()
