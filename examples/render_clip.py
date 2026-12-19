"""Example: drop-in batch rendering of a clip folder or NumPy arrays with RobotDLSS-RT."""
import argparse
from robotdlss_rt import RobotDLSS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clip_dir", help="Path to a RobotDLSS clip directory")
    parser.add_argument("-o", "--out-dir", required=True, help="Directory to write rendered MP4/PNGs")
    parser.add_argument("--model", default=None, help="Bundle path or HF Hub repo id (or set ROBOTDLSS_RT_BUNDLE)")
    parser.add_argument("--speed", default="fast", choices=("balanced", "fast"))
    args = parser.parse_args()

    model = RobotDLSS.from_pretrained(args.model, speed=args.speed)
    _, info = model.render_clip(args.clip_dir, out_dir=args.out_dir)
    print(f"Done: {info['frames']} frames at {info['fps']} FPS -> {args.out_dir}")


if __name__ == "__main__":
    main()
