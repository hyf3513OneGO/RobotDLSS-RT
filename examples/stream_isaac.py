"""Example: mount RobotDLSS-RT directly onto an Isaac Sim or Isaac Lab camera in 1 line."""
from robotdlss_rt import RobotDLSS


def run_isaac_lab(camera, references: str = "ref0.jpg"):
    """Isaac Lab (isaaclab.sensors.Camera / TiledCamera) with zero-copy GPU tensor output."""
    model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="100fps")
    renderer = model.attach_isaac(camera, references=references, env_index=0)

    renderer.reset()  # call on episode reset (<0.01 ms)
    for _ in range(500):
        # sim.step() / scene.update(dt)
        real_gpu_chw = renderer.render_tensor()  # (3, 512, 512) uint8 GPU tensor
        # or numpy RGB: real_rgb = renderer.render()
    renderer.close()


def run_isaac_sim(camera, references: str = "ref0.jpg"):
    """Isaac Sim (omni.isaac.sensor.Camera / isaacsim.sensors.camera.Camera)."""
    model = RobotDLSS.from_pretrained("HUANGYIFEI/RobotDLSS-RT", tier="50fps")
    renderer = model.attach_isaac(camera, references=references)

    renderer.reset()
    for _ in range(500):
        # world.step(render=True)
        real_rgb = renderer.render()  # (512, 512, 3) uint8 numpy array
    renderer.close()
