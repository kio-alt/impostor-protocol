"""Launch the graphical simulation viewer for The Impostor Protocol.

Usage:
    python visualize.py [--seed N] [--speed slow|normal|fast] [--autoplay] [--random-roles]
"""

from __future__ import annotations

import argparse
import os
import warnings

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch random agents play The Impostor Protocol.")
    parser.add_argument("--seed", type=int, default=None, help="Seed for a reproducible sequence of episodes.")
    parser.add_argument("--speed", choices=["slow", "normal", "fast"], default="normal", help="Autoplay speed.")
    parser.add_argument("--autoplay", action="store_true", help="Start autoplay immediately.")
    parser.add_argument("--random-roles", action="store_true", help="Shuffle roles each episode (seeded).")
    parser.add_argument("--fps", type=int, default=60, help="Target frame rate.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from environment import GameConfig
        from visualization.renderer import SimulationApp
    except ImportError as exc:
        raise SystemExit(f"Missing dependency: {exc}. Install requirements with: pip install -r requirements.txt")

    app = SimulationApp(
        seed=args.seed,
        config=GameConfig(random_roles=args.random_roles),
        speed=args.speed.upper(),
        autoplay=args.autoplay,
        fps=args.fps,
    )
    app.run()


if __name__ == "__main__":
    main()
