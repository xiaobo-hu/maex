"""LIBERO-PRO scene, frozen π₀.₅ transport, and physical step recording."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic

import imageio.v2 as imageio
import numpy as np
from benchmark.libero.adapter import LiberoRobotPort
from benchmark.libero.environment import LiberoStep
from benchmark.libero.preprocessing import (
    LIBERO_DUMMY_ACTION,
    LIBERO_ENV_RESOLUTION,
    quat2axisangle,
)
from rpent.robots.components.pi05_vla_client import Pi05VLAClient
from rpent.utils.rpc import make_rpc_client
from rpent.utils.rpc.http_rpc import HttpRpcServer

from roboagent import ActionChunk, ExecutionFeedback, Observation
from roboagent.utils.ee_pose import (
    EePose,
    EePoseAdjustmentConfig,
    build_osc_action,
    pose_from_observation,
    target_is_reached,
    workspace_motion_is_allowed,
)

from .executor import validate_action

SUITES = {"long-task": "libero_10_task", "long-swap": "libero_10_swap"}
CONTROL_HZ = 20
CHUNK_SIZE = 5
WARMUP_STEPS = 15
HOME_STEPS = 30
WORKSPACE = EePoseAdjustmentConfig(
    workspace_min_m=(-0.90, -0.90, 0.12),
    workspace_max_m=(0.95, 0.95, 1.65),
    translation_tolerance_m=0.01,
    rotation_tolerance_deg=5.0,
)


@dataclass(frozen=True, slots=True)
class Case:
    suite: str
    task: int
    seed: int
    init_state_id: int
    instruction: str
    bddl_file: str

    @property
    def label(self) -> str:
        return f"{self.suite}/task{self.task:02d}/seed{self.seed:02d}"


def load_suite(suite: str):
    """Load the exact variant and task order from the LIBERO-PRO distribution."""
    from liberopro.liberopro.benchmark import get_benchmark

    return get_benchmark(SUITES[suite])()


def list_cases(seeds: tuple[int, ...] = tuple(range(1, 11))) -> list[Case]:
    """Match RPent's seed-to-init mapping and keep development states selectable."""
    cases = []
    for suite in SUITES:
        benchmark = load_suite(suite)
        if benchmark.get_num_tasks() != 10:
            raise ValueError(f"Expected ten tasks in {SUITES[suite]}")
        for task in range(10):
            task_spec = benchmark.get_task(task)
            trial_count = len(benchmark.get_task_init_states(task))
            if not all(0 <= seed < trial_count for seed in seeds):
                raise ValueError(f"{suite} task {task} does not contain all requested initial states")
            for seed in seeds:
                cases.append(Case(
                    suite, task, seed, seed % trial_count, task_spec.language,
                    str(Path(task_spec.problem_folder) / task_spec.bddl_file),
                ))
    return cases


class LiberoProEnvironment:
    """Use the native BDDL success check and record each applied 7D action."""

    def __init__(self, case: Case, max_steps: int, path: Path, render_device: int) -> None:
        self.case = case
        self.max_steps = max_steps
        self.path = path
        self.render_device = render_device
        self.env = None
        self.video = None
        self.trajectory = None
        self.latest: dict[str, np.ndarray] = {}
        self.steps = 0
        self.success = False
        self.started = 0.0
        self.initial_sha256 = ""
        self.initial_views_sha256 = ""
        self.settled_state: list[float] = []

    def reset(self, *, seed: int | None = None) -> dict[str, np.ndarray]:
        from liberopro.liberopro import get_libero_path
        from liberopro.liberopro.envs import OffScreenRenderEnv

        if self.env is not None or seed not in (None, self.case.seed):
            raise ValueError("An episode may only reset to its fixed initial state once")
        suite = load_suite(self.case.suite)
        initial = suite.get_task_init_states(self.case.task)[self.case.init_state_id]
        self.initial_sha256 = hashlib.sha256(np.asarray(initial).tobytes()).hexdigest()
        np.random.seed(self.case.seed)
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(Path(get_libero_path("bddl_files")) / self.case.bddl_file),
            camera_heights=LIBERO_ENV_RESOLUTION,
            camera_widths=LIBERO_ENV_RESOLUTION,
            render_gpu_device_id=self.render_device,
            control_freq=CONTROL_HZ,
            horizon=self.max_steps + WARMUP_STEPS,
        )
        self.env.seed(self.case.seed)
        self.env.reset()
        self.env.set_init_state(initial)
        for _ in range(WARMUP_STEPS):
            self.latest, _, _, _ = self.env.step(LIBERO_DUMMY_ACTION)
        self.success = bool(self.env.check_success())
        front, wrist = self.views()
        self.settled_state = self.env.sim.get_state().flatten().tolist()
        self.initial_views_sha256 = hashlib.sha256(front.tobytes() + wrist.tobytes()).hexdigest()
        self.video = imageio.get_writer(
            self.path / "rollout.mp4", fps=CONTROL_HZ // 2,
            codec="libx264", ffmpeg_params=["-threads", "1"],
        )
        self.video.append_data(np.concatenate((front, wrist), axis=1))
        self.trajectory = (self.path / "actions.jsonl").open("w", encoding="utf-8", buffering=1)
        self.started = monotonic()
        self.record(None)
        return self.latest

    def views(self) -> tuple[np.ndarray, np.ndarray]:
        return tuple(
            self.latest[key][::-1, ::-1].copy()
            for key in ("agentview_image", "robot0_eye_in_hand_image")
        )

    def state(self) -> np.ndarray:
        return np.concatenate((
            self.latest["robot0_eef_pos"],
            quat2axisangle(self.latest["robot0_eef_quat"]),
            self.latest["robot0_gripper_qpos"],
        ))

    @property
    def done(self) -> bool:
        return self.success or self.steps >= self.max_steps

    def step(self, action: Sequence[float]) -> LiberoStep:
        if self.env is None or self.done:
            raise RuntimeError("No action is authorized outside an active LIBERO-PRO episode")
        self.latest, reward, terminated, _ = self.env.step(np.asarray(action))
        self.steps += 1
        self.success = bool(terminated)
        self.record(action)
        if self.steps % 2 == 0 or self.done:
            self.video.append_data(np.concatenate(self.views(), axis=1))
        return LiberoStep(self.latest, reward, self.done, self.success)

    def record(self, action: Sequence[float] | None) -> None:
        row = {
            "step": self.steps, "seconds": monotonic() - self.started,
            "action": action, "state": self.state().tolist(),
            "complete": self.success,
        }
        self.trajectory.write(json.dumps(row, separators=(",", ":")) + "\n")

    def close(self) -> None:
        try:
            if self.video is not None:
                if self.steps % 2 and not self.done:
                    self.video.append_data(np.concatenate(self.views(), axis=1))
                self.video.close()
        finally:
            if self.trajectory is not None:
                self.trajectory.close()
            if self.env is not None:
                self.env.close()


class LiberoProRobot(LiberoRobotPort):
    """Add the LIBERO OSC implementation of MemSpec's guarded home recovery."""

    def __init__(self, environment: LiberoProEnvironment, build_observation) -> None:
        super().__init__(environment, build_observation)
        self.home = None

    async def reset(self, seed: int | None = None) -> Observation:
        observation = await super().reset(seed)
        observation.robot_state["gripper_command"] = -1.0
        self.home = pose_from_observation(observation)
        return observation

    async def return_to_home(
        self, gripper_command: float, cancel_event: asyncio.Event | None = None,
    ) -> ExecutionFeedback:
        observation = await self.observe(cancel_event)
        pose = pose_from_observation(observation)
        home = self.home
        if home is None:
            raise RuntimeError("Reset must establish a recovery pose")
        z = min(max(home.position[2], pose.position[2]) + 0.04, 1.55)
        waypoints = (EePose((*pose.position[:2], z), pose.axis_angle),
                     EePose((*home.position[:2], z), home.axis_angle),
                     home)
        steps = 0
        status = "running"
        for target in waypoints:
            while steps < HOME_STEPS and not target_is_reached(pose, target, WORKSPACE):
                if not workspace_motion_is_allowed(pose, target, WORKSPACE):
                    break
                started = monotonic()
                action = build_osc_action(pose, target, gripper_command, WORKSPACE)
                feedback = await self.execute_action_chunk(ActionChunk([action]), cancel_event)
                observation = feedback.observation
                pose = pose_from_observation(observation)
                steps += feedback.executed_steps
                status = feedback.status
                if status != "running":
                    return ExecutionFeedback(status, observation, steps, {"home_pose_reached": False})
                await asyncio.sleep(max(0.0, 1 / CONTROL_HZ - (monotonic() - started)))
            if not target_is_reached(pose, target, WORKSPACE):
                break
        return ExecutionFeedback(
            status, observation, steps, {"home_pose_reached": target_is_reached(pose, home, WORKSPACE)},
        )


class LiberoPi05:
    """Share the same frozen checkpoint, raw camera preprocessing and prefix."""

    def __init__(self, endpoint: str, environment: LiberoProEnvironment) -> None:
        self.client = Pi05VLAClient(make_rpc_client(endpoint), embodiment="libero")
        self.environment = environment
        self.calls: list[dict] = []

    async def infer(self, instruction: str, observation: Observation | None = None) -> list[list[float]]:
        main, wrist = self.environment.views()
        request = {
            "main_images": main, "wrist_images": wrist, "states": self.environment.state(),
            "task_descriptions": instruction,
        }
        call = {"at_step": self.environment.steps, "instruction": instruction,
                "started": monotonic() - self.environment.started}
        self.calls.append(call)
        try:
            values = await asyncio.to_thread(self.client.predict, request)
            actions = [validate_action(row) for row in values[:CHUNK_SIZE]]
            if len(actions) != CHUNK_SIZE:
                raise ValueError(f"Expected {CHUNK_SIZE} policy actions, received {len(actions)}")
            call["status"] = "ok"
            return actions
        finally:
            call["finished"] = monotonic() - self.environment.started


@dataclass(frozen=True)
class Prediction:
    observation: dict
    result: Future


class PolicyBatcher:
    """Coalesce independent episode requests for one unchanged RPent backend."""

    def __init__(self, port: int, batch_size: int) -> None:
        self.client = make_rpc_client(f"http://127.0.0.1:{port}")
        self.batch_size = batch_size
        self.pending: Queue[Prediction | None] = Queue()
        self.server = HttpRpcServer(("127.0.0.1", 0), self.dispatch)
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.server_thread = Thread(target=self.server.serve_forever, daemon=True)
        self.batch_thread = Thread(target=self.predict_batches, daemon=True)

    def __enter__(self) -> PolicyBatcher:
        self.batch_thread.start()
        self.server_thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.server.shutdown()
        self.pending.put(None)
        self.batch_thread.join()
        self.server.server_close()

    def dispatch(self, method: str, args: tuple, kwargs: dict):
        if method != "vla.predict" or len(args) not in (1, 2) or kwargs:
            raise ValueError(f"Unsupported batch RPC method {method}")
        if len(args) == 2 and args[1]:
            raise ValueError("The LIBERO batch endpoint uses the frozen eval defaults")
        prediction = Prediction(args[0], Future())
        self.pending.put(prediction)
        return prediction.result.result(timeout=27)

    def predict_batches(self) -> None:
        while (first := self.pending.get()) is not None:
            predictions = [first]
            deadline = monotonic() + 0.012
            while len(predictions) < self.batch_size:
                try:
                    item = self.pending.get(timeout=max(0.0, deadline - monotonic()))
                except Empty:
                    break
                if item is None:
                    self.pending.put(None)
                    break
                predictions.append(item)
            observations = [prediction.observation for prediction in predictions]
            try:
                batch = {
                    key: np.concatenate([obs[key] for obs in observations], axis=0)
                    for key in ("main_images", "wrist_images", "states")
                }
                batch["extra_view_images"] = None
                batch["task_descriptions"] = [obs["task_descriptions"][0] for obs in observations]
                actions = np.asarray(self.client.call("vla.predict", (batch,), timeout_s=25))
                if actions.shape != (len(predictions), CHUNK_SIZE, 7):
                    raise ValueError(f"Invalid batched policy output shape {actions.shape}")
            except Exception as error:
                for prediction in predictions:
                    prediction.result.set_exception(error)
            else:
                for index, prediction in enumerate(predictions):
                    prediction.result.set_result(actions[index:index + 1])
