"""Live sumo-gui demo of SkyGuard (closed loop).

    python -m aerov2x.conflict.demo_gui                       # Normal channel (50 ms / 5 %)
    python -m aerov2x.conflict.demo_gui --condition baseline  # on-board sensors only
    python -m aerov2x.conflict.demo_gui --condition poor --seed 3 --duration 300

Colours: magenta = distracted driver ignoring the YIELD sign,
orange = vehicle that currently has a warning, red = braking because of it,
red line = predicted conflict, blue disc = UAV camera footprint,
grey blocks = buildings that occlude the drivers' view.
"""
import argparse

import aerov2x.config as C
from aerov2x.conflict import sim_sumo
from aerov2x.conflict.evaluation import safety_metrics
from aerov2x.conflict.persistence import DEFAULT_POLICY, POLICIES


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", default="normal", choices=list(C.CONDITION_BY_NAME))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--open-loop", action="store_true", help="warnings only, drivers do not react")
    ap.add_argument("--policy", choices=POLICIES, default=DEFAULT_POLICY)
    ap.add_argument("--headless", action="store_true", help="run without GUI (for testing)")
    args = ap.parse_args()
    cond = C.CONDITION_BY_NAME[args.condition]
    print(f"SkyGuard demo: condition={cond.name}, seed={args.seed}")
    r = sim_sumo.run(args.seed, [cond], duration=args.duration, closed_loop=not args.open_loop, policies=[args.policy],
                     gui=not args.headless, verbose=True, overlay_headless=args.headless)
    print("Crossing pairs:", safety_metrics(r["gt"]))
    print("Collisions, any direction:", r["collisions"].summary())


if __name__ == "__main__":
    main()
