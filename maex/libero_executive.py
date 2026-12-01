"""Task-level policy execution and evidence-gated repair for LIBERO-PRO."""

from __future__ import annotations

import asyncio
from math import dist
from time import monotonic

from openai import APIError

from roboagent import ActionChunk
from roboagent.observer.types import ObservationEvent

from .executive import Executive, IntentGate
from .executor import PI05
from .memory import EvidenceGate, gripper_width
from .schema import ActiveTask, EvidenceWindow, Outcome, Predicate

NATIVE_FRACTION = 0.65
STALL_STEPS = 45
LIBERO_VERIFY_PROMPT = """Assess only the named predicates using the provided scene and wrist images.
Return one judgment per goal, with exact frame labels, and a short summary.
Use unknown when the object, aperture or switch is obscured or motion is still in progress.
For a clear wrong result use false and cite contradiction from a latest view.

Every true judgment must cite identity for the actual named object or fixture.
For placed, cite identity and destination from the latest views. For supported,
cite two different times including the latest view. Show the same object at the
intended destination, stationary and independently supported at both times.
Anything between the fingers, in flight, beside the receptacle, or held just
over it is insufficient. Include hand_clear from the latest front view if the
arm is out of the named door or drawer's moving path. During an explicit visual
recheck, hand_clear can still be cited when the previously placed object is occluded.
For held, cite effect in a current view only when the named object is lifted.
For opened, cite effect from the latest front view and aperture at the latest time
when the named compartment is sufficiently accessible. For closed, cite effect
showing the panel seated against its frame in the latest view.
For activated, cite current effect only if the state of the switch or burner
shows the fixture is on. Use earlier frames to identify its resting position.
For poured, cite effect showing a tilt toward the target, followed by upright.
Use the facet names exactly. Name only visible evidence."""


class LiberoExecutive(Executive):
    """Continue the native task while preparing a repair tree in the background."""

    async def initialize_tree(self, task: str) -> None:
        planning = asyncio.create_task(super().initialize_tree(task))
        try:
            self.log("native_policy_started", instruction=task)
            await self.run_native(task, int(self.limits.max_steps * NATIVE_FRACTION), detect_stall=True)
            if self.result is not None:
                return
            if not planning.done():
                await self.run_native(task, self.limits.max_steps, until_plan=planning)
            if self.result is not None:
                return
            await planning
            if self.tree is None:
                return
            self.log("native_policy_yielded", step=self.executor.latest.sequence)
            await self.audit_native_outcomes()
            if self.memory.progress == len(self.tree.plan.goals):
                self.log("native_policy_resumed", reason="official_completion_pending")
                await self.run_native(task, self.limits.max_steps)
                if self.result is None:
                    self.stop("safety_stop", "Native policy left the guarded workspace")
            else:
                self.prepare_native_handoff()
        finally:
            if not planning.done():
                self.log("request_cancelled", worker="initial_plan")
                planning.cancel()
                await asyncio.gather(planning, return_exceptions=True)

    def prepare_native_handoff(self) -> None:
        """Establish a stationary predecessor when closure needs current clearance."""
        assert self.tree is not None
        progress = self.memory.progress
        if progress == 0:
            return
        candidate = self.candidate_for(progress)
        if candidate is None:
            return
        reason = IntentGate.blocked(candidate, self.executor, self.memory, self.tree, self.working)
        if reason == "placement_or_door_clearance_unknown" and self.transition(progress - 1, "hold_position"):
            self.log("native_clearance_hold", closure_step=progress)

    async def run_native(
        self, task: str, limit: int, *, detect_stall: bool = False, until_plan: asyncio.Task | None = None,
    ) -> None:
        """Dispatch the authorized task instruction and yield at a chunk boundary."""
        while self.executor.latest.sequence < limit and self.result is None:
            if not self.executor.inside_workspace() or (until_plan is not None and until_plan.done()):
                return
            if detect_stall and self.native_stalled():
                self.log("native_policy_stalled", window_steps=STALL_STEPS)
                return
            self.vla_count += 1
            actions = await self.executor.policy.infer(task, self.executor.latest.observation)
            eligible = limit - self.executor.latest.sequence
            for action in actions[:eligible]:
                if self.result is not None or not self.executor.inside_workspace():
                    return
                began = monotonic()
                feedback = await self.executor.robot.execute_action_chunk(
                    ActionChunk([action]), self.executor.cancel_event,
                )
                if feedback.executed_steps != 1 or feedback.observation is None:
                    raise RuntimeError("Native control requires one acknowledged simulator step")
                frame = ObservationEvent(self.executor.latest.sequence + 1, monotonic(), feedback.observation)
                self.executor.latest = frame
                self.publish_frame(frame)
                if feedback.status in {"success", "failure"}:
                    self.stop(feedback.status, f"Native execution ended with {feedback.status}")
                    return
                await asyncio.sleep(max(0.0, self.executor.period - (monotonic() - began)))

    def native_stalled(self) -> bool:
        if self.executor.latest.sequence < 100:
            return False
        frames = tuple(self.working.frames)[-STALL_STEPS:]
        origin = frames[0].observation.robot_state
        widths = [gripper_width(frame.observation) for frame in frames]
        if any(width is None for width in widths):
            return False
        return max(widths) - min(widths) < 0.006 and all(
            dist(frame.observation.robot_state["eef_position"], origin["eef_position"]) < 0.012
            and dist(frame.observation.robot_state["eef_axis_angle"], origin["eef_axis_angle"]) < 0.12
            for frame in frames
        )

    async def audit_native_outcomes(self) -> None:
        """Seed the tree with current, visually established outcomes from native control."""
        assert self.tree is not None
        if not self.executor.inside_workspace():
            return
        start = self.memory.progress
        while start < len(self.tree.plan.goals):
            goals = []
            for index in range(start, min(start + 2, len(self.tree.plan.goals))):
                goal = self.tree.goal(index, self.memory)
                if goal is None or goal.predicate in {Predicate.HELD, Predicate.POURED}:
                    break
                goals.append((index, goal))
            if not goals:
                return
            sample = ActiveTask(start, goals[0][1], 0, 0, 0, 0, PI05)
            frames = self.working.sample(sample, inspect=True, settled_placement=True)
            if len(frames) < 2:
                return
            self.observer_count += 1
            focus = "Assess current effects of the task-level policy. Keep uncertain effects open."
            window = EvidenceWindow(
                self.observer_count, self.episode_id, sample, frames, tuple(goals), focus,
                clearance=None, at_boundary=True,
            )
            self.log("native_audit_requested", id=window.request_id,
                     goal_steps=[index for index, _ in goals], frames=window.frame_refs())
            try:
                assessment, usage = await self.observer.verify(window)
            except (APIError, RuntimeError, ValueError, TimeoutError) as error:
                self.log("native_audit_failed", id=window.request_id, error=type(error).__name__)
                return
            self.log("native_audit_returned", id=window.request_id, judgments=assessment, usage=usage)
            judgments = {value.step: value for value in assessment.judgments}
            for index, goal in goals:
                if index not in judgments:
                    return
                check = EvidenceGate.check(window, judgments[index], self.library.templates[goal.predicate].evidence)
                self.record_fact(index, window.end, check, window)
                if check.outcome != Outcome.TRUE:
                    return
            start = self.memory.progress
