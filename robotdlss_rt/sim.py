"""Direct plug-and-play simulator adapters for RobotDLSS-RT.

Provides:
  - ``MuJoCoRenderer`` (alias ``MuJoCoHook``): wraps ``mujoco.Renderer`` directly
    and returns photorealistic 512x512 RGB frames from live ``mj_data`` at 50+ FPS.
    Imports ``mujoco`` lazily so ``robotdlss-rt`` has zero hard dependency on MuJoCo.
  - ``GymWrapper``: drop-in Gymnasium / Gym / ManiSkill / RoboSuite / IsaacLab wrapper
    that translates simulator RGB observations into photorealistic 512x512 RGB on every
    ``reset()`` and ``step(action)``.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Union

import numpy as np

from .api import RobotDLSS, StreamSession

_ROBOT_ID = 1
_UNKNOWN_ID = 255
_GREY = 128


def _camera_c2w_opengl(mj_data, cam_id: int) -> np.ndarray:
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = np.asarray(mj_data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
    c2w[:3, 3] = np.asarray(mj_data.cam_xpos[cam_id], dtype=np.float64).reshape(3)
    return c2w


def _build_mujoco_id_tables(
    mj_model,
    robot_bodies: Sequence[str],
    object_bodies: Dict[str, int],
    unmodelled_geoms: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    import mujoco

    def body_id(name: str) -> int:
        bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise ValueError(f"MuJoCo body {name!r} not found in model")
        return bid

    named = {body_id(n): _ROBOT_ID for n in robot_bodies}
    for name, iid in object_bodies.items():
        if not 10 <= int(iid) <= 254:
            raise ValueError(f"Object {name!r} id {iid} must be in 10..254")
        named[body_id(name)] = int(iid)

    body_to_id = np.zeros(mj_model.nbody, dtype=np.uint8)
    for b in range(mj_model.nbody):
        p = b
        while p != 0 and p not in named:
            p = int(mj_model.body_parentid[p])
        body_to_id[b] = named.get(p, 0)
    geom_to_id = body_to_id[mj_model.geom_bodyid].copy()

    geom_infill = np.zeros(mj_model.ngeom, dtype=bool)
    for gname in unmodelled_geoms:
        gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid < 0:
            raise ValueError(f"MuJoCo geom {gname!r} not found in model")
        geom_infill[gid] = True
    return geom_to_id, geom_infill


class MuJoCoRenderer:
    """Mount RobotDLSS-RT directly onto a live MuJoCo simulation.

    Example::

        import mujoco
        from robotdlss_rt import RobotDLSS, MuJoCoRenderer

        dlss = RobotDLSS.from_pretrained(speed="fast")
        renderer = MuJoCoRenderer(
            dlss, mj_model, camera="front",
            references="my_clip/refs",
            width=384, height=384,       # sim render res (384 is fastest; output is always 512x512!)
        )
        renderer.reset()
        for _ in range(500):
            mujoco.mj_step(mj_model, mj_data)
            real_rgb = renderer.render(mj_data)   # (512, 512, 3) uint8
    """

    def __init__(
        self,
        model: RobotDLSS,
        mj_model: Any,
        camera: Union[str, int],
        references: Union[str, Path, np.ndarray],
        *,
        width: int = 384,
        height: int = 384,
        out_side: int = 512,
        static: bool = False,
        robot_bodies: Optional[Sequence[str]] = None,
        object_bodies: Optional[Dict[str, int]] = None,
        unmodelled_geoms: Optional[Sequence[str]] = None,
        use_depth: bool = True,
        max_refs: int = 8,
        aligned: bool = False,
        infill: bool = False,
        ref_c2w: Optional[np.ndarray] = None,
        ref_fovy: Optional[float] = None,
        mj_renderer: Any = None,
        stabilize: bool = True,
    ):
        self._dlss = model
        self._mj_model = mj_model
        self._camera = camera
        self._width = int(width)
        self._height = int(height)
        self._use_depth = bool(use_depth)
        self._owns_renderer = mj_renderer is None

        # Resolve camera id and fovy (works with real mujoco OR duck-typed mock MjModel)
        if isinstance(camera, int):
            self._cam_id = camera
            self._cam_name = str(camera)
        else:
            try:
                import mujoco
                self._cam_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camera))
            except ImportError:
                if hasattr(mj_model, "camera_name2id"):
                    self._cam_id = int(mj_model.camera_name2id(camera))
                else:
                    raise
            if self._cam_id < 0:
                raise ValueError(f"MuJoCo camera {camera!r} not found in model")
            self._cam_name = camera

        fovy = float(mj_model.cam_fovy[self._cam_id])
        self._fovy = fovy
        self._extent = float(getattr(getattr(mj_model, "stat", None), "extent", 10.0))
        self._zfar = float(getattr(getattr(mj_model, "vis", None), "map", None).zfar) * self._extent if hasattr(getattr(mj_model, "vis", None), "map") else 50.0

        if mj_renderer is None:
            import mujoco
            self._renderer = mujoco.Renderer(mj_model, height=self._height, width=self._width)
        else:
            self._renderer = mj_renderer

        self._use_seg = bool(robot_bodies or object_bodies or unmodelled_geoms)
        if self._use_seg:
            self._geom_to_id, self._geom_infill = _build_mujoco_id_tables(
                mj_model,
                robot_bodies or (),
                object_bodies or {},
                unmodelled_geoms or (),
            )
        else:
            self._geom_to_id = self._geom_infill = None

        self.session: StreamSession = model.stream(
            references,
            fovy=fovy,
            convention="opengl",
            static=static,
            name=self._cam_name,
            max_refs=max_refs,
            aligned=aligned,
            infill=infill or bool(unmodelled_geoms),
            short_side=out_side,
            ref_c2w=ref_c2w,
            ref_fovy=ref_fovy if ref_fovy is not None else fovy,
            stabilize=stabilize,
        )

    def _capture_sim(self, mj_data: Any) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
        r = self._renderer
        r.update_scene(mj_data, camera=self._camera)
        rgb = r.render().copy()

        depth = None
        if self._use_depth:
            r.enable_depth_rendering()
            r.update_scene(mj_data, camera=self._camera)
            depth = r.render().astype(np.float32)
            r.disable_depth_rendering()
            depth = np.where(np.isfinite(depth) & (depth > 0.0) & (depth < self._zfar * 0.99), depth, 0.0).astype(np.float32)

        ids = None
        if self._use_seg:
            import mujoco
            r.enable_segmentation_rendering()
            r.update_scene(mj_data, camera=self._camera)
            seg = r.render()
            r.disable_segmentation_rendering()
            obj, typ = seg[..., 0], seg[..., 1]
            hit = obj >= 0
            is_geom = hit & (typ == int(mujoco.mjtObj.mjOBJ_GEOM))
            ids = np.full(obj.shape, _UNKNOWN_ID, dtype=np.uint8)
            ids[is_geom] = self._geom_to_id[obj[is_geom]]
            infill_mask = ~hit
            infill_mask[is_geom] |= self._geom_infill[obj[is_geom]]
            if infill_mask.any():
                rgb[infill_mask] = _GREY
                if depth is not None:
                    depth[infill_mask] = 0.0
                ids[infill_mask] = _UNKNOWN_ID

        c2w = _camera_c2w_opengl(mj_data, self._cam_id)
        return rgb, depth, ids, c2w

    def reset(self) -> None:
        """Call on episode reset to clear Anchor/Prev temporal state."""
        self.session.reset()

    def render(self, mj_data: Any) -> np.ndarray:
        """Capture current MuJoCo frame and return photorealistic (H, W, 3) uint8 RGB."""
        rgb, depth, ids, c2w = self._capture_sim(mj_data)
        return self.session.step(rgb, depth=depth, cam_to_world=c2w, ids=ids)

    def render_raw_and_real(self, mj_data: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return both (sim_rgb, photoreal_rgb) for side-by-side logging or video recording."""
        rgb, depth, ids, c2w = self._capture_sim(mj_data)
        real = self.session.step(rgb, depth=depth, cam_to_world=c2w, ids=ids)
        return rgb, real

    def close(self) -> None:
        self.session.close()
        if self._owns_renderer and hasattr(self._renderer, "close"):
            self._renderer.close()


MuJoCoHook = MuJoCoRenderer


class GymWrapper:
    """Drop-in Gymnasium / Gym / RL simulator wrapper that translates RGB observations in real time.

    Supports:
      - Dict observations (e.g. ``obs["rgb"]``, optional ``obs["depth"]``, ``obs["cam_to_world"]``, ``obs["ids"]``)
      - Plain image ndarray observations (``obs`` is ``(H, W, 3)`` uint8)
      - Custom ``extract_fn(obs, info) -> (rgb, depth, cam_to_world, ids)`` for any simulator
        (Isaac Lab, ManiSkill, RoboSuite, Sapien, Genesis, PyBullet, MuJoCo-Playground, etc.)
      - Both Gymnasium 5-tuple ``(obs, rew, term, trunc, info)`` and legacy Gym 4-tuple ``(obs, rew, done, info)``.
    """

    def __init__(
        self,
        env: Any,
        model: RobotDLSS,
        references: Union[str, Path, np.ndarray],
        *,
        rgb_key: str = "rgb",
        depth_key: Optional[str] = "depth",
        pose_key: Optional[str] = "cam_to_world",
        ids_key: Optional[str] = None,
        out_key: Optional[str] = None,
        extract_fn: Optional[Callable[[Any, dict], tuple]] = None,
        focal: Optional[float] = None,
        fovy: Optional[float] = None,
        cam_to_world: Optional[np.ndarray] = None,
        convention: str = "opengl",
        static: bool = False,
        short_side: int = 512,
        max_refs: int = 8,
        aligned: bool = False,
        infill: bool = False,
        ref_c2w: Optional[np.ndarray] = None,
        ref_fovy: Optional[float] = None,
        stabilize: bool = True,
    ):
        self.env = env
        self._rgb_key = rgb_key
        self._depth_key = depth_key
        self._pose_key = pose_key
        self._ids_key = ids_key
        self._out_key = out_key or rgb_key
        self._extract_fn = extract_fn

        self.session: StreamSession = model.stream(
            references,
            focal=focal,
            fovy=fovy,
            cam_to_world=cam_to_world,
            convention=convention,
            static=static,
            max_refs=max_refs,
            aligned=aligned,
            infill=infill,
            short_side=short_side,
            ref_c2w=ref_c2w,
            ref_fovy=ref_fovy,
            stabilize=stabilize,
        )

    def __getattr__(self, name: str):
        return getattr(self.env, name)

    def _translate(self, obs: Any, info: dict) -> Any:
        if self._extract_fn is not None:
            out = self._extract_fn(obs, info)
            rgb = out[0]
            depth = out[1] if len(out) > 1 else None
            c2w = out[2] if len(out) > 2 else None
            ids = out[3] if len(out) > 3 else None
        elif isinstance(obs, dict):
            rgb = obs[self._rgb_key]
            depth = obs.get(self._depth_key) if self._depth_key else None
            c2w = obs.get(self._pose_key) if self._pose_key else None
            ids = obs.get(self._ids_key) if self._ids_key else None
        else:
            rgb, depth, c2w, ids = obs, None, None, None

        real_rgb = self.session.step(rgb, depth=depth, cam_to_world=c2w, ids=ids)
        if isinstance(obs, dict):
            new_obs = dict(obs)
            new_obs[self._out_key] = real_rgb
            return new_obs
        return real_rgb

    def reset(self, *args, **kwargs):
        self.session.reset()
        out = self.env.reset(*args, **kwargs)
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
            obs, info = out
            return self._translate(obs, info), info
        return self._translate(out, {})

    def step(self, action):
        out = self.env.step(action)
        if len(out) == 5:
            obs, rew, term, trunc, info = out
            return self._translate(obs, info), rew, term, trunc, info
        obs, rew, done, info = out
        return self._translate(obs, info), rew, done, info

    def close(self):
        self.session.close()
        if hasattr(self.env, "close"):
            return self.env.close()
