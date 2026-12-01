"""运行 RoboCerebra Ideal 的冻结 VLA，通过原生环境判据记录整局和子目标进度。"""

import argparse
import hashlib
import json
import os
import pickle
import random
from pathlib import Path
from time import perf_counter

import imageio.v2 as imageio
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05 import processor_pi05  # noqa: F401
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.smolvla import processor_smolvla  # noqa: F401
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.processor.converters import (
    batch_to_transition,
    policy_action_to_transition,
    transition_to_batch,
    transition_to_policy_action,
)
from lerobot.processor.pipeline import PolicyProcessorPipeline
from robosuite import load_controller_config
from safetensors.torch import load_file, load_model
from scipy.spatial.transform import Rotation
from transformers import GemmaTokenizer

from libero.libero.envs import TASK_MAPPING
from libero.libero.envs.bddl_utils import get_problem_info

PROJECT = Path(__file__).resolve().parents[2]
EXTERNAL = PROJECT / "benchmark" / ".external"
MODELS = PROJECT / "models" / "lerobot"
CHECKPOINTS = {"smolvla": "smolvla_robocerebra", "pi05": "pi05_libero_finetuned"}
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
FPS = 20
STEPS_PER_SUBTASK = 150
SETTLE_STEPS = 15


def main():
    """加载指定策略并运行一次完整的全局指令闭环。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, choices=CHECKPOINTS)
    parser.add_argument("--case", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--chunk-steps", type=int, default=10, choices=range(1, 51))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    benchmark = EXTERNAL / "RoboCerebraBench"
    case = f"case{args.case}"
    task_dir = benchmark / "Ideal" / case
    description = (task_dir / "task_description.txt").read_text().splitlines()
    instruction = next(
        line.removeprefix("Task:").strip() for line in description if line.startswith("Task:")
    )
    max_steps = (
        STEPS_PER_SUBTASK * sum(line.startswith("Step:") for line in description) - SETTLE_STEPS
    )
    goal = {}
    for name, entries in json.loads((task_dir / "goal.json").read_text()).items():
        predicates = [entry["state_pair"] for entry in entries]
        goal[name] = [[verb.lower(), *arguments] for verb, *arguments in predicates]
    with (benchmark / "init_files" / "Ideal" / f"{case}.init").open("rb") as file:
        initial_state = pickle.load(file)  # 官方数据锁定到 README 中的提交。

    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0")
    checkpoint = MODELS / CHECKPOINTS[args.policy]
    print(f"Loading frozen {args.policy} from {checkpoint}", flush=True)
    policy, preprocess, postprocess = load_policy(args.policy, checkpoint, device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    (bddl,) = task_dir.glob("*.bddl")
    problem = get_problem_info(str(bddl))["problem_name"]
    env = TASK_MAPPING[problem](
        bddl_file_name=str(bddl),
        robots=["Panda"],
        controller_configs=load_controller_config(default_controller="OSC_POSE"),
        has_renderer=False,
        has_offscreen_renderer=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        ignore_done=True,
        use_camera_obs=True,
        reward_shaping=True,
        camera_heights=256,
        camera_widths=256,
        control_freq=FPS,
    )
    try:
        result = run_episode(
            env,
            initial_state,
            goal,
            instruction,
            policy,
            preprocess,
            postprocess,
            args,
            device,
            max_steps,
        )
    finally:
        env.close()
    result.update(
        policy=args.policy,
        checkpoint=str(checkpoint.relative_to(PROJECT)),
        case=f"Ideal/{case}",
        seed=args.seed,
        instruction=instruction,
        control_hz=FPS,
        max_steps=max_steps,
        chunk_steps=args.chunk_steps,
        settle_steps=SETTLE_STEPS,
        gpu=torch.cuda.get_device_name(device),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    (args.output / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)


def load_policy(name, checkpoint, device):
    """按原 checkpoint 的预处理和归一化加载策略，缺失参数时停止。"""
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = str(device)
    config.compile_model = False
    weights = str(checkpoint / "model.safetensors")
    if name == "smolvla":
        vlm_processor = str(MODELS / "smolvlm2_processor")
        config.vlm_model_name = vlm_processor
        config.load_vlm_weights = False  # 完整策略 checkpoint 已包含微调后的 VLM 参数。
        policy = SmolVLAPolicy(config)
        policy.load_state_dict(load_file(weights), strict=True, assign=True)
        tokenizer = {"tokenizer_name": vlm_processor}
    else:
        config.gradient_checkpointing = False
        policy = PI05Policy(config)
        load_model(policy, weights, strict=True)
        vocab_file = EXTERNAL / "robocerebra-runtime" / "paligemma-tokenizer" / "tokenizer.model"
        tokenizer = {"tokenizer": GemmaTokenizer(vocab_file=str(vocab_file), add_eos_token=False)}
    policy.to(device).eval().requires_grad_(False)
    preprocess = PolicyProcessorPipeline.from_pretrained(
        checkpoint,
        config_filename="policy_preprocessor.json",
        overrides={"device_processor": {"device": str(device)}, "tokenizer_processor": tokenizer},
        to_transition=batch_to_transition,
        to_output=transition_to_batch,
    )
    postprocess = PolicyProcessorPipeline.from_pretrained(
        checkpoint,
        config_filename="policy_postprocessor.json",
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    return policy, preprocess, postprocess


@torch.inference_mode()
def run_episode(
    env, initial_state, goal, instruction, policy, preprocess, postprocess, args, device, max_steps
):
    """从一次初态恢复后连续步进，检测官方目标并保存双视角与动作轨迹。"""
    env.reset()
    env.sim.set_state_from_flattened(initial_state)
    env.sim.forward()
    env._post_process()
    env._update_observables(force=True)
    for _ in range(SETTLE_STEPS):
        observation, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    states = [env.sim.get_state().flatten()]
    completed_by_object, completed, success = env._check_success(goal)
    goal_count = sum(len(actions) for actions in goal.values())

    wrist_key = (
        "observation.images.wrist_image"
        if args.policy == "smolvla"
        else "observation.images.image2"
    )
    executed_actions, completion, calls = [], [int(completed)], []
    started = perf_counter()
    with imageio.get_writer(args.output / "rollout.mp4", fps=FPS, codec="libx264") as video:
        video.append_data(np.concatenate([observation[key][::-1, ::-1] for key in CAMERAS], axis=1))
        while not success and len(executed_actions) < max_steps:
            proprioception = np.concatenate(
                (
                    observation["robot0_eef_pos"],
                    Rotation.from_quat(observation["robot0_eef_quat"]).as_rotvec(),
                    observation["robot0_gripper_qpos"],
                )
            ).astype(np.float32)
            frame = {
                "observation.images.image": np.ascontiguousarray(
                    observation[CAMERAS[0]][::-1, ::-1]
                ),
                wrist_key: np.ascontiguousarray(observation[CAMERAS[1]][::-1, ::-1]),
                "observation.state": proprioception,
            }
            begin = perf_counter()
            inputs = preprocess(
                prepare_observation_for_inference(
                    frame, device, task=instruction, robot_type="franka"
                )
            )
            actions = postprocess(policy.predict_action_chunk(inputs)).squeeze(0).cpu().numpy()
            calls.append({"step": len(executed_actions), "seconds": perf_counter() - begin})
            if actions.shape != (50, 7) or not np.isfinite(actions).all():
                raise ValueError(f"Expected 50 finite 7D actions, received shape {actions.shape}")
            native_actions = np.clip(actions[: args.chunk_steps], -1.0, 1.0)
            if args.policy == "smolvla":
                native_actions[:, 6] = np.where(native_actions[:, 6] < 0.5, 1.0, -1.0)
            for action in native_actions[: max_steps - len(executed_actions)]:
                observation, _, _, _ = env.step(action)
                completed_by_object, completed, success = env._check_success(goal)
                executed_actions.append(action)
                completion.append(int(completed))
                states.append(env.sim.get_state().flatten())
                video.append_data(
                    np.concatenate([observation[key][::-1, ::-1] for key in CAMERAS], axis=1)
                )
                if completed > completion[-2]:
                    print(
                        f"Step {len(executed_actions)}: {completed}/{goal_count} transitions",
                        flush=True,
                    )
                if success:
                    break
    elapsed = perf_counter() - started
    np.savez_compressed(
        args.output / "trajectory.npz",
        states=np.asarray(states),
        actions=np.asarray(executed_actions, dtype=np.float32),
        completed_goals=np.asarray(completion),
    )
    (args.output / "vla_calls.json").write_text(json.dumps(calls, indent=2) + "\n")
    return {
        "success": bool(success),
        "steps": len(executed_actions),
        "wall_seconds": elapsed,
        "completed_goals": int(completed),
        "total_goals": goal_count,
        "subtask_rate": completed / goal_count,
        "completion_percent_by_object": completed_by_object,
        "vla_calls": len(calls),
        "vla_seconds": sum(call["seconds"] for call in calls),
        "initial_state_sha256": hashlib.sha256(np.asarray(initial_state).tobytes()).hexdigest(),
        "settled_state_sha256": hashlib.sha256(states[0].tobytes()).hexdigest(),
        "stop_reason": "success" if success else "step_limit",
    }


if __name__ == "__main__":
    main()
