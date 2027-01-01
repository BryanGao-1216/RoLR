# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-episode trace & video recorder for LIBERO / LIBERO-plus rollouts.

Saves under ``<episode_dir>``:
  - ``video.mp4``: side-by-side ``[agentview | eye_in_hand]`` rollout video at control Hz
  - ``frames/step_XXXX_agentview.png`` and ``frames/step_XXXX_wrist.png``: every simulation frame (upright RGB)
  - ``steps.jsonl``: per-step state, action, reward, done, phase, and active plan linkage
  - ``requests/req_XXXX_img_YY_*.png``: exact multi-frame images passed into every VLM call
  - ``requests.jsonl``: full prompt, forced-start prefix, raw/think output, decoded plan, holds, and latency
  - ``meta.json``: episode summary and configuration
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import plan_codec


def _to_list(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return [_to_list(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    return x


def _upright_rgb(obs: dict, cam: str) -> np.ndarray:
    return np.ascontiguousarray(obs[cam][::-1, ::-1]).astype(np.uint8)


class _VideoWriter:
    """Streaming RGB video writer with graceful fallbacks: imageio -> ffmpeg CLI -> OpenCV -> PIL GIF."""

    def __init__(self, out_dir: Path, fps: float) -> None:
        self.out_dir = out_dir
        self.fps = float(fps)
        self.backend: str | None = None
        self.video_relpath: str | None = None
        self.num_frames = 0
        self._writer: Any = None
        self._proc: subprocess.Popen | None = None
        self._gif_frames: list[Image.Image] = []

    def _init_backend(self, height: int, width: int) -> None:
        mp4_path = self.out_dir / "video.mp4"

        # 1. imageio (ffmpeg plugin)
        try:
            import imageio.v2 as imageio  # type: ignore

            try:
                self._writer = imageio.get_writer(
                    str(mp4_path), fps=self.fps, codec="libx264", macro_block_size=1, quality=8
                )
            except Exception:
                self._writer = imageio.get_writer(str(mp4_path), fps=self.fps, macro_block_size=1)
            self.backend = "imageio"
            self.video_relpath = mp4_path.name
            return
        except Exception:
            self._writer = None

        # 2. ffmpeg CLI
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            try:
                enc_out = subprocess.run(
                    [ffmpeg, "-hide_banner", "-encoders"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5,
                ).stdout
            except Exception:
                enc_out = ""
            vcodec = "libx264" if "libx264" in enc_out else "mpeg4"
            cmd = [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", f"{self.fps:g}", "-i", "-",
                "-an", "-vcodec", vcodec, "-pix_fmt", "yuv420p", str(mp4_path),
            ]
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                self._proc = proc
                self.backend = f"ffmpeg:{vcodec}"
                self.video_relpath = mp4_path.name
                return
            except Exception:
                pass

        # 3. OpenCV
        try:
            import cv2  # type: ignore

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(mp4_path), fourcc, self.fps, (width, height))
            if writer.isOpened():
                self._writer = writer
                self.backend = "cv2"
                self.video_relpath = mp4_path.name
                return
            writer.release()
        except Exception:
            pass

        # 4. PIL GIF fallback (always available)
        self.backend = "pil_gif"
        self.video_relpath = "video.gif"

    def append(self, rgb_frame: np.ndarray) -> None:
        h, w = rgb_frame.shape[:2]
        if self.backend is None:
            self._init_backend(h, w)
        self.num_frames += 1
        if self.backend == "imageio":
            self._writer.append_data(rgb_frame)
        elif self.backend and self.backend.startswith("ffmpeg:"):
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(rgb_frame.tobytes())
        elif self.backend == "cv2":
            self._writer.write(rgb_frame[:, :, ::-1])
        else:
            self._gif_frames.append(Image.fromarray(rgb_frame))

    def close(self) -> None:
        if self.backend == "imageio" and self._writer is not None:
            self._writer.close()
            self._writer = None
        elif self.backend and self.backend.startswith("ffmpeg:") and self._proc is not None:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait()
            self._proc = None
        elif self.backend == "cv2" and self._writer is not None:
            self._writer.release()
            self._writer = None
        elif self.backend == "pil_gif" and self._gif_frames:
            gif_path = self.out_dir / "video.gif"
            self._gif_frames[0].save(
                gif_path,
                save_all=True,
                append_images=self._gif_frames[1:],
                duration=max(1, int(round(1000.0 / self.fps))),
                loop=0,
            )
            self._gif_frames.clear()


class EpisodeRecorder:
    """Records complete per-step frames/actions, per-request VLM I/O, and rollout video for one episode."""

    def __init__(
        self,
        out_dir: str | Path,
        suite: str,
        task: str,
        episode_idx: int,
        instruction: str,
        stats: dict,
        fps: float = 20.0,
        extra_meta: dict | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.frames_dir = self.out_dir / "frames"
        self.requests_dir = self.out_dir / "requests"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.requests_dir.mkdir(parents=True, exist_ok=True)

        self.suite = suite
        self.task = task
        self.episode_idx = int(episode_idx)
        self.instruction = instruction
        self.stats = stats
        self.fps = float(fps)
        self.extra_meta = dict(extra_meta or {})

        self._steps_fh = open(self.out_dir / "steps.jsonl", "w", encoding="utf-8")
        self._reqs_fh = open(self.out_dir / "requests.jsonl", "w", encoding="utf-8")
        self._video = _VideoWriter(self.out_dir, fps=self.fps)
        self._req_count = 0
        self._step_count = 0
        self._closed = False

    def _save_obs_frame(self, sim_step: int, obs: dict, suffix: str = "") -> tuple[str, str]:
        tag = f"step_{sim_step:04d}{suffix}"
        agent_rgb = _upright_rgb(obs, "agentview_image")
        wrist_rgb = _upright_rgb(obs, "robot0_eye_in_hand_image")

        agent_rel = f"frames/{tag}_agentview.png"
        wrist_rel = f"frames/{tag}_wrist.png"
        Image.fromarray(agent_rgb).save(self.out_dir / agent_rel)
        Image.fromarray(wrist_rgb).save(self.out_dir / wrist_rel)

        side_by_side = np.concatenate([agent_rgb, wrist_rgb], axis=1)
        self._video.append(side_by_side)
        return agent_rel, wrist_rel

    def on_request(
        self,
        *,
        sim_step: int,
        t: int,
        ahead: bool,
        committed_steps: int,
        images: list[Image.Image],
        instruction: str,
        prefix: str,
        reply: dict,
        full_plan_text: str,
        anchor_pos: Any,
        anchor_rotvec: Any,
        anchor_grip: float,
        plan: plan_codec.Plan,
        holds: dict[int, int],
        timing: dict,
    ) -> int:
        req_id = self._req_count
        self._req_count += 1

        cam_names = ("agentview", "wrist")
        img_rels: list[str] = []
        for idx, im in enumerate(images):
            h_idx = idx // 2
            cam = cam_names[idx % 2]
            rel = f"requests/req_{req_id:04d}_img_{idx:02d}_h{h_idx}_{cam}.png"
            im.convert("RGB").save(self.out_dir / rel)
            img_rels.append(rel)

        start_grip, parsed_kfs = plan_codec.parse(full_plan_text)
        keyframes = [
            {"dt": int(dt), "values": _to_list(vals), "gripper_switch": _to_list(sw)}
            for dt, vals, sw in parsed_kfs
        ]

        record = {
            "request_id": req_id,
            "sim_step": int(sim_step),
            "t": int(t),
            "ahead": bool(ahead),
            "committed_steps": int(committed_steps),
            "instruction": instruction,
            "input_images": img_rels,
            "prefix": prefix,
            "prompt": reply.get("prompt"),
            "think_prompt": reply.get("think_prompt"),
            "action_prompt": reply.get("action_prompt"),
            "think_output": reply.get("think"),
            "raw_output": reply.get("text"),
            "full_plan_text": full_plan_text,
            "anchor_pos": _to_list(anchor_pos),
            "anchor_rotvec": _to_list(anchor_rotvec),
            "anchor_grip": float(anchor_grip),
            "decoded_plan": {
                "start_grip": _to_list(start_grip),
                "num_steps": len(plan),
                "keyframes": keyframes,
                "pos": _to_list(plan.pos),
                "rotvec": _to_list(plan.rotvec),
                "grip": _to_list(plan.grip),
            },
            "holds": {str(k): int(v) for k, v in sorted(holds.items())},
            "timing": _to_list(timing),
            "marks": _to_list(reply.get("marks")),
            "finish": reply.get("finish"),
        }
        self._reqs_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._reqs_fh.flush()
        return req_id

    def on_step(
        self,
        *,
        sim_step: int,
        t: int,
        phase: str,
        obs: dict,
        eef_pos: Any,
        eef_rotvec: Any,
        setpoint_pos: Any,
        setpoint_rotvec: Any,
        grip: float,
        action: Any,
        reward: float,
        done: bool,
        plan_request_id: int | None,
        plan_step_k: int | None,
        plan_len: int | None,
        request_ids: list[int],
    ) -> None:
        agent_rel, wrist_rel = self._save_obs_frame(sim_step, obs)
        record = {
            "sim_step": int(sim_step),
            "t": int(t),
            "phase": phase,
            "agentview_frame": agent_rel,
            "wrist_frame": wrist_rel,
            "eef_pos": _to_list(eef_pos),
            "eef_rotvec": _to_list(eef_rotvec),
            "setpoint_pos": _to_list(setpoint_pos),
            "setpoint_rotvec": _to_list(setpoint_rotvec),
            "grip": float(grip),
            "action": _to_list(action),
            "reward": float(reward),
            "done": bool(done),
            "plan_request_id": plan_request_id,
            "plan_step_k": plan_step_k,
            "plan_len": plan_len,
            "request_ids_triggered": list(request_ids),
        }
        self._steps_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._step_count += 1

    def finish(
        self,
        *,
        success: bool,
        final_obs: dict | None,
        final_sim_step: int,
        eef_pose: tuple[Any, Any] | None,
        motion_steps: int,
        hold_steps: int,
        startup_hold_steps: int,
    ) -> None:
        if self._closed:
            return
        self._closed = True
        final_frames = None
        if final_obs is not None:
            agent_rel, wrist_rel = self._save_obs_frame(final_sim_step, final_obs, suffix="_final")
            final_frames = {"agentview_frame": agent_rel, "wrist_frame": wrist_rel}
            if eef_pose is not None:
                final_frames["eef_pos"] = _to_list(eef_pose[0])
                final_frames["eef_rotvec"] = _to_list(eef_pose[1])

        self._steps_fh.close()
        self._reqs_fh.close()
        self._video.close()

        meta = {
            "suite": self.suite,
            "task": self.task,
            "episode_idx": self.episode_idx,
            "instruction": self.instruction,
            "success": bool(success),
            "total_sim_steps": int(self._step_count),
            "motion_steps": int(motion_steps),
            "hold_steps": int(hold_steps),
            "startup_hold_steps": int(startup_hold_steps),
            "num_requests": int(self._req_count),
            "video_path": self._video.video_relpath,
            "video_backend": self._video.backend,
            "video_fps": self.fps,
            "num_video_frames": int(self._video.num_frames),
            "final_state": final_frames,
            "plan_config": self.stats.get("plan"),
            "history": self.stats.get("history"),
            "history_stride": self.stats.get("history_stride"),
            "reasoning_order": self.stats.get("reasoning_order"),
            "use_reasoning": self.stats.get("use_reasoning"),
            **self.extra_meta,
        }
        (self.out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
