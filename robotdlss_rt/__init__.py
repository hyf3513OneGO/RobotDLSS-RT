"""RobotDLSS-RT: real-time 34-100 FPS zero-teacher 512x512 sim-to-real renderer & direct simulator mount.

Drop-in API compatible with ``allenai/RobotDLSS``:

    from robotdlss_rt import RobotDLSS, View

    model = RobotDLSS.from_pretrained(speed="fast")
    out = model.render(views=[View(...)], references="my_clip/refs", fps=15)

Direct simulator mounting:

    from robotdlss_rt import RobotDLSS, MuJoCoRenderer, GymWrapper

    session = model.stream(references="my_clip/refs", fovy=45.0, convention="opengl")
    real_rgb = session.step(sim_rgb, depth=sim_depth, cam_to_world=c2w)
"""
from .api import SPEEDS, TIERS, RobotDLSS, StreamSession, View, load_clip, save_clip, save_outputs
from .sim import GymWrapper, IsaacCameraRenderer, MuJoCoHook, MuJoCoRenderer

__all__ = [
    "RobotDLSS",
    "View",
    "StreamSession",
    "MuJoCoRenderer",
    "MuJoCoHook",
    "IsaacCameraRenderer",
    "GymWrapper",
    "SPEEDS",
    "TIERS",
    "load_clip",
    "save_clip",
    "save_outputs",
]
