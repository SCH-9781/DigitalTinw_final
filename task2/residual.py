"""Learn a feed-forward aim correction from complete Panda rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np

from control import IKController
from env import Task2Env
from evaluate import run_episode, save_video, summarize
from policies import NOMINAL, POLICIES
from probe import planner_coefs
from twin import load_twin


class CorrectedPolicy:
    """Reuse the manipulation primitive, changing only its commanded goal."""
    def __init__(self, task, correction):
        self.primitive = POLICIES[task](NOMINAL)
        self.correction = correction

    def reset(self, env, obs):
        aim = obs["goal"] + self.correction
        self.primitive.reset(env, dict(obs, goal=aim))
        self.primitive.info["commanded_goal"] = aim.tolist()

    def __getattr__(self, name):
        return getattr(self.primitive, name)


def fit_correction(task, rows):
    errors = []
    for row in rows:
        if task == "alpha":
            if not (row["released"] and row["at_rest"]):
                continue
            endpoint = row["final"][:2]
        else:
            endpoint = row["second_impact"]
            if endpoint is None:
                continue
        errors.append(np.subtract(row["goal"], endpoint))
    if len(errors) < 3:
        raise ValueError(f"Only {len(errors)} usable calibration endpoints")
    # Median limits the influence of failed grasps or atypical collisions.
    return np.median(errors, axis=0), len(errors)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=POLICIES, required=True)
    ap.add_argument("--twin", default="placeholder")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--calibration", type=int, default=10)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.seeds < 1 or args.calibration < 3:
        ap.error("Need at least one evaluation seed and three calibration trials")
    args.out.mkdir(parents=True, exist_ok=True)
    twin = load_twin(args.twin)
    coefs, _ = planner_coefs(twin)
    env = Task2Env(args.task, twin, render="overview" if args.video else None)
    try:
        ctl = IKController(env.model)
        nominal = POLICIES[args.task](NOMINAL)
        calibration = [run_episode(env, nominal, ctl, seed)
                       for seed in range(max(1000, args.seeds), max(1000, args.seeds) + args.calibration)]
        delta, used = fit_correction(args.task, calibration)
        results = dict(twin=twin, task=args.task, calibration=calibration,
                       usable=used, correction_m=delta.tolist(), results={})
        for name, policy in [("nominal", nominal), ("ABC", POLICIES[args.task](coefs["ABC"])),
                             ("residual", CorrectedPolicy(args.task, delta))]:
            rows = []
            for seed in range(args.seeds):
                record = args.video and name == "residual" and seed == 0
                rows.append(run_episode(env, policy, ctl, seed, record=record))
                if record:
                    save_video(env.frames, args.out / f"{args.task}_seed0.mp4")
            stats = summarize(rows)
            results["results"][name] = dict(summary=stats, episodes=rows)
            print(args.task, name, stats, flush=True)
        (args.out / f"{args.task}.json").write_text(
            json.dumps(results, indent=1, ensure_ascii=False, default=float, allow_nan=False) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
