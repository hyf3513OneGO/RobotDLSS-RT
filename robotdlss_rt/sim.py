"""Direct plug-and-play simulator adapters for RobotDLSS-RT.

Provides:
  - ``MuJoCoRenderer`` (alias ``MuJoCoHook``): wraps ``mujoco.Renderer`` directly
    and returns photorealistic 512x512 RGB frames from live ``mj_data`` at 34-100 FPS.
    Imports ``mujoco`` lazily so ``robotdlss-rt`` has zero hard dependency on MuJoCo.
  - ``IsaacCameraRenderer``: wraps an Isaac Sim (``Camera``) or Isaac Lab
    (``Camera`` / ``TiledCamera``) sensor with zero hard dependency on Isaac Sim,
    supporting both numpy ``render()`` and zero-copy GPU ``render_tensor()``.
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


def _quat_wxyz_to_c2w(pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert translation (3,) + unit quaternion (w, x, y, z) to a (4, 4) camera-to-world matrix."""
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0
    else:
        w, x, y, z = q / n
    c2w = np.eye(4, dtype=np.float64)
    c2w[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    c2w[0, 1] = 2.0 * (x * y - z * w)
    c2w[0, 2] = 2.0 * (x * z + y * w)
    c2w[1, 0] = 2.0 * (x * y + z * w)
    c2w[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    c2w[1, 2] = 2.0 * (y * z - x * w)
    c2w[2, 0] = 2.0 * (x * z - y * w)
    c2w[2, 1] = 2.0 * (y * z + x * w)
    c2w[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    c2w[:3, 3] = p
    return c2w


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class IsaacCameraRenderer:
    """Mount RobotDLSS-RT directly onto a live Isaac Sim or Isaac Lab camera sensor.

    Supports both:
      - **Isaac Lab** (``isaaclab.sensors.Camera`` / ``TiledCamera``): reads
        ``camera.data.output["rgb"]``, optional ``distance_to_image_plane`` / ``depth``,
        ``pos_w`` + ``quat_w_opengl`` (or ``quat_w_ros``), and ``intrinsic_matrices``;
        keeps GPU RGB tensors on-device when calling ``render_tensor()``.
      - **Isaac Sim** (``omni.isaac.sensor.Camera`` / ``isaacsim.sensors.camera.Camera``):
        reads ``get_rgb()`` / ``get_rgba()``, optional ``get_depth()``, ``get_world_pose()``,
        and ``get_intrinsics_matrix()`` / ``get_vertical_fov()``.

    Zero hard dependency on ``isaacsim`` or ``isaaclab`` at import time.
    """

    def __init__(
        self,
        model: RobotDLSS,
        camera: Any,
        references: Union[str, Path, np.ndarray],
        *,
        env_index: int = 0,
        fovy: Optional[float] = None,
        focal: Optional[float] = None,
        convention: Optional[str] = None,
        static: bool = False,
        use_depth: bool = True,
        use_pose: bool = True,
        depth_max_m: float = 50.0,
        out_side: int = 512,
        name: str = "isaac_cam",
        max_refs: int = 8,
        aligned: bool = False,
        infill: bool = False,
        ref_c2w: Optional[np.ndarray] = None,
        ref_fovy: Optional[float] = None,
        stabilize: bool = True,
    ):
        self._dlss = model
        self._camera = camera
        self._env_index = int(env_index)
        self._use_depth = bool(use_depth)
        self._use_pose = bool(use_pose)
        self._depth_max_m = float(depth_max_m)

        # Auto-detect Isaac Lab vs Isaac Sim and infer convention / intrinsics when available
        self._is_isaaclab = hasattr(camera, "data") and hasattr(getattr(camera, "data", None), "output")
        inferred_conv = convention
        if inferred_conv is None:
            if self._is_isaaclab and getattr(camera.data, "quat_w_opengl", None) is not None:
                inferred_conv = "opengl"
            elif self._is_isaaclab and getattr(camera.data, "quat_w_ros", None) is not None:
                inferred_conv = "opencv"
            else:
                inferred_conv = "opengl"
        self._convention = inferred_conv

        inferred_fovy = fovy
        inferred_focal = focal
        if inferred_fovy is None and inferred_focal is None:
            inferred_fovy, inferred_focal = self._infer_intrinsics()
        if inferred_fovy is None and inferred_focal is None:
            inferred_fovy = 50.0

        self.session: StreamSession = model.stream(
            references,
            focal=inferred_focal,
            fovy=inferred_fovy,
            convention=self._convention,
            static=static,
            name=name,
            max_refs=max_refs,
            aligned=aligned,
            infill=infill,
            short_side=out_side,
            ref_c2w=ref_c2w,
            ref_fovy=ref_fovy if ref_fovy is not None else inferred_fovy,
            stabilize=stabilize,
        )

    def _infer_intrinsics(self) -> tuple[Optional[float], Optional[float]]:
        cam = self._camera
        if self._is_isaaclab:
            K_all = getattr(cam.data, "intrinsic_matrices", None)
            if K_all is not None:
                K = _to_numpy(K_all[self._env_index]).reshape(3, 3)
                fy = float(K[1, 1])
                rgb = cam.data.output.get("rgb")
                if rgb is not None and fy > 0.0:
                    H = int(rgb.shape[-3])
                    return float(math.degrees(2.0 * math.atan((H / 2.0) / fy))), None
                if fy > 0.0:
                    return None, fy
        else:
            if hasattr(cam, "get_vertical_fov"):
                try:
                    vfov = float(cam.get_vertical_fov())
                    # Isaac Sim returns radians (~0.5..2.0); handle degrees defensively
                    return (math.degrees(vfov) if vfov <= 3.5 else vfov), None
                except Exception:
                    pass
            if hasattr(cam, "get_intrinsics_matrix"):
                try:
                    K = _to_numpy(cam.get_intrinsics_matrix()).reshape(3, 3)
                    fy = float(K[1, 1])
                    if fy > 0.0:
                        return None, fy
                except Exception:
                    pass
        return None, None

    def _capture(self, keep_rgb_tensor: bool = False):
        cam = self._camera
        depth = None
        c2w = None

        if self._is_isaaclab:
            out = cam.data.output
            rgb_raw = out["rgb"]
            rgb_i = rgb_raw[self._env_index] if rgb_raw.ndim == 4 else rgb_raw
            if rgb_i.shape[-1] == 4:
                rgb_i = rgb_i[..., :3]
            if keep_rgb_tensor and hasattr(rgb_i, "detach"):
                rgb = rgb_i.detach()
            else:
                arr = _to_numpy(rgb_i)
                rgb = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8) if arr.dtype != np.uint8 else np.ascontiguousarray(arr)

            if self._use_depth:
                d_raw = out.get("distance_to_image_plane")
                if d_raw is None:
                    d_raw = out.get("depth")
                if d_raw is not None:
                    d_i = d_raw[self._env_index] if d_raw.ndim == 4 or (d_raw.ndim == 3 and d_raw.shape[-1] != 1) else d_raw
                    d_np = _to_numpy(d_i).astype(np.float32)
                    if d_np.ndim == 3 and d_np.shape[-1] == 1:
                        d_np = d_np[..., 0]
                    depth = np.where(np.isfinite(d_np) & (d_np > 0.0) & (d_np < self._depth_max_m), d_np, 0.0).astype(np.float32)

            if self._use_pose:
                pos_w = getattr(cam.data, "pos_w", None)
                q_all = getattr(cam.data, "quat_w_opengl", None) if self._convention == "opengl" else getattr(cam.data, "quat_w_ros", None)
                if q_all is None:
                    q_all = getattr(cam.data, "quat_w_world", None)
                if pos_w is not None and q_all is not None:
                    p = _to_numpy(pos_w[self._env_index] if pos_w.ndim == 2 else pos_w)
                    q = _to_numpy(q_all[self._env_index] if q_all.ndim == 2 else q_all)
                    c2w = _quat_wxyz_to_c2w(p, q)
        else:
            if hasattr(cam, "get_rgb"):
                rgb_raw = cam.get_rgb()
            elif hasattr(cam, "get_rgba"):
                rgb_raw = cam.get_rgba()[..., :3]
            else:
                raise AttributeError("Isaac camera must provide data.output['rgb'], get_rgb(), or get_rgba()")
            if keep_rgb_tensor and hasattr(rgb_raw, "detach"):
                rgb = rgb_raw.detach()
            else:
                arr = _to_numpy(rgb_raw)
                if arr.shape[-1] == 4:
                    arr = arr[..., :3]
                rgb = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8) if arr.dtype != np.uint8 else np.ascontiguousarray(arr)

            if self._use_depth and hasattr(cam, "get_depth"):
                d_raw = cam.get_depth()
                if d_raw is not None:
                    d_np = _to_numpy(d_raw).astype(np.float32)
                    if d_np.ndim == 3 and d_np.shape[-1] == 1:
                        d_np = d_np[..., 0]
                    depth = np.where(np.isfinite(d_np) & (d_np > 0.0) & (d_np < self._depth_max_m), d_np, 0.0).astype(np.float32)

            if self._use_pose and hasattr(cam, "get_world_pose"):
                pose = cam.get_world_pose()
                if pose is not None and len(pose) == 2:
                    c2w = _quat_wxyz_to_c2w(_to_numpy(pose[0]), _to_numpy(pose[1]))

        return rgb, depth, c2w

    def reset(self) -> None:
        """Call on episode reset to clear temporal Anchor/Prev state."""
        self.session.reset()

    def render(self) -> np.ndarray:
        """Capture current Isaac camera frame and return photorealistic (H, W, 3) uint8 RGB."""
        rgb, depth, c2w = self._capture(keep_rgb_tensor=False)
        return self.session.step(rgb, depth=depth, cam_to_world=c2w)

    def render_tensor(self):
        """Capture current Isaac camera frame and return photorealistic (3, H, W) uint8 GPU tensor (zero CPU round-trip)."""
        rgb, depth, c2w = self._capture(keep_rgb_tensor=True)
        return self.session.step_tensor(rgb, depth=depth, cam_to_world=c2w)

    def render_raw_and_real(self) -> tuple[np.ndarray, np.ndarray]:
        """Return both (sim_rgb, photoreal_rgb) for side-by-side logging or video recording."""
        rgb, depth, c2w = self._capture(keep_rgb_tensor=False)
        real = self.session.step(rgb, depth=depth, cam_to_world=c2w)
        return rgb, real

    def close(self) -> None:
        self.session.close()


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
