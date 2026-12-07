"""Render one fixed-scenario VTOL comparison video for the paper website.

This wrapper leaves ``examples.vtol_tt_gk`` unchanged. It selects the requested
algorithm through that module's configuration variables, replaces only the
recording resolution and nonessential preview window, and writes a web-ready
source MP4 for subsequent compression.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np


def _add_event_status_overlay(frame, event_active: bool):
    """Add a legible event-state label to a web-resolution frame."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    text = "Event-Active" if event_active else "Event-Inactive"
    color = (255, 55, 55) if event_active else (35, 220, 100)
    font_size = max(24, image.height // 30)

    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            font_size,
        )
    except OSError:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)

    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0]
    height = box[3] - box[1]
    padding_x = font_size // 2
    padding_y = font_size // 3
    x = image.width - width - padding_x - 24
    y = 24

    draw.rounded_rectangle(
        (
            x - padding_x,
            y - padding_y,
            x + width + padding_x,
            y + height + padding_y,
        ),
        radius=max(5, font_size // 3),
        fill=(0, 0, 0),
        outline=color,
        width=max(2, font_size // 10),
    )
    draw.text((x, y), text, fill=color, font=font)
    return np.asarray(image)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("nominal", "tt", "et"), required=True)
    parser.add_argument(
        "--execution-mode",
        choices=("sync", "async"),
        default="async",
    )
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.duration < 0.01:
        parser.error("--duration must be at least 0.01")
    if args.max_iterations < 1:
        parser.error("--max-iterations must be positive")
    if args.fps < 1:
        parser.error("--fps must be positive")
    if args.width < 2 or args.height < 2:
        parser.error("--width and --height must be at least 2")

    return args


def main() -> None:
    args = _parse_args()

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("MPLBACKEND", "Agg")

    import matplotlib.pyplot as plt

    import examples.vtol_tt_gk as simulation
    from crazyflow import Sim
    from gatekeeper.environment import CuboidObstacleField3D

    args.output.parent.mkdir(parents=True, exist_ok=True)

    simulation.GATEKEEPER_MODE = args.mode
    simulation.EXECUTION_MODE = args.execution_mode
    simulation.START = np.array([-25.0, -3.0, 10.0], dtype=np.float32)
    simulation.GOAL = np.array([100.0, -3.0, 10.0], dtype=np.float32)
    simulation.CAMERA = {
        **simulation.CAMERA,
        "distance": 82.0,
        "lookat": [25.0, -6.0, 9.0],
    }
    simulation.VIDEO_FPS = args.fps
    simulation.VIDEO_PATH = args.output
    simulation.SVG_FRAME_DIRECTORY = args.output.with_name(
        f"{args.output.stem}_frames_svg"
    )

    # The paper rendering shows the bounded wind field. These values are the
    # visualization settings already retained as comments in vtol_tt_gk.py.
    simulation.WIND_ARROW_MIN_LENGTH = 0.75
    simulation.WIND_ARROW_MAX_LENGTH = 5.0
    simulation.WIND_ARROW_MIN_WIDTH = 0.025
    simulation.WIND_ARROW_MAX_WIDTH = 0.1

    # The city XML renders a ground plane, but the research example does not
    # include it in the gatekeeper obstacle field. Add it only for these web
    # recordings so the visualized vehicle cannot plan a route underground.
    original_from_dicts = CuboidObstacleField3D.from_dicts.__func__
    ground = {
        "cx": 30.0,
        "cy": 0.0,
        "cz": -50.0,
        "hx": 250.0,
        "hy": 150.0,
        "hz": 50.0,
    }

    def from_dicts_with_ground(cls, obstacles, **kwargs):
        return original_from_dicts(cls, (*obstacles, ground), **kwargs)

    CuboidObstacleField3D.from_dicts = classmethod(from_dicts_with_ground)

    # A nominal-only run has no event state to display.
    if args.mode == "nominal":
        simulation.add_event_status_overlay = lambda frame, _: frame
    else:
        simulation.add_event_status_overlay = _add_event_status_overlay

    # Website exports do not need editable interval snapshots.
    simulation.save_vector_snapshot_svg = lambda *_, **__: None

    original_render = Sim.render

    def render_at_web_resolution(self, *render_args, **render_kwargs):
        render_kwargs["width"] = args.width
        render_kwargs["height"] = args.height
        return original_render(self, *render_args, **render_kwargs)

    Sim.render = render_at_web_resolution

    # vtol_tt_gk.py updates a Matplotlib preview while recording. Retain its
    # control flow but avoid redrawing a second, invisible copy of every frame.
    original_subplots = plt.subplots

    class ImageHandle:
        def set_data(self, _frame) -> None:
            return None

    def lightweight_subplots(*subplots_args, **subplots_kwargs):
        figure, axis = original_subplots(*subplots_args, **subplots_kwargs)
        axis.imshow = lambda _frame: ImageHandle()
        figure.canvas.draw_idle = lambda: None
        figure.canvas.flush_events = lambda: None
        return figure, axis

    plt.subplots = lightweight_subplots
    plt.show = lambda *_, **__: None
    plt.pause = lambda *_: None

    csv_path = args.output.with_suffix(".csv")
    sys.argv = [
        "vtol_tt_gk",
        "--duration",
        str(args.duration),
        "--max-iterations",
        str(args.max_iterations),
        "--output",
        str(csv_path),
    ]
    simulation.main()


if __name__ == "__main__":
    main()
