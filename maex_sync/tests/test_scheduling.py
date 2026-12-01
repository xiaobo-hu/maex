"""验证模型回执、物理动作与终止遵循串行调度。"""

import asyncio
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import pytest
from roboagent.observer.types import ObservationEvent
from roboagent.types import ExecutionFeedback, ImageFrame, Observation
from roboagent.utils.ee_pose import EePoseAdjustmentConfig

from maex_sync.executive import Executive, Limits
from maex_sync.executor import Executor
from maex_sync.memory import ProcedureLibrary
from maex_sync.schema import Assessment, Goal, Judgment, Plan, TreePatch
from maex_sync.timing import verify_serial_timing

LIBRARY = ProcedureLibrary.load(Path(__file__).parents[1] / "procedures.json")


@pytest.mark.parametrize("observer_times_out", (False, True))
async def test_planner_and_observer_finish_before_next_action_block(observer_times_out: bool) -> None:
    observation = Observation(
        rgb=ImageFrame("front"), wrist_rgb=ImageFrame("wrist"),
        robot_state={"eef_position": [0.0, 0.0, 0.65], "eef_axis_angle": [0.0, 0.0, 0.0],
                     "gripper_qpos": [0.04, -0.04]},
    )
    first = ObservationEvent(0, monotonic(), observation)
    sent = []
    actions = []
    events = []

    class Planner:
        async def plan(self, task, observation, feedback):
            return Plan(goals=(Goal(predicate="placed", target="cookies", destination="microwave",
                                    instruction="place cookies inside the microwave"),)), {}

        async def expand(self, *args):
            await asyncio.sleep(0)
            events.append("planned")
            return TreePatch(branches=()), {}

    class Policy:
        async def infer(self, *args):
            sent.append(monotonic())
            events.append("infer")
            return [[0.0] * 7] * 3

    class Robot:
        async def execute_action_chunk(self, chunk, cancel_event):
            actions.append(chunk)
            return ExecutionFeedback("success" if len(actions) == 6 else "running", observation, 1)

    class Observer:
        async def verify(self, window):
            assert window.end == len(actions) == 3
            if observer_times_out:
                await asyncio.Event().wait()
            await asyncio.sleep(0)
            events.append("verified")
            return Assessment(judgments=(Judgment(step=0, outcome="unknown", support=(), summary="Occluded"),)), {}

    executor = Executor(Robot(), Policy(), first, EePoseAdjustmentConfig(), 1000)
    episode = await Executive(Planner(), Observer(), executor, LIBRARY, Limits(
        max_steps=6, verify_stride=2, planner_calls=3, wall_seconds=0.7,
    )).run("Place cookies inside the microwave.")
    assert episode.status == ("timeout" if observer_times_out else "success")
    assert events == (["planned", "infer"] if observer_times_out else ["planned", "infer", "verified", "infer"])
    terminal = next(e["at"] for e in episode.details["journal"] if e["event"] == "terminate")
    trace = {"episode": asdict(episode), "timing": {
        "first_observation_at": first.captured_at, "terminated_at": terminal, "vla_sent_at": sent,
    }}
    phases = verify_serial_timing(trace)
    assert phases == {"initial": 1, "expand": 1, "verify": 1, "motion": 1 if observer_times_out else 2}
