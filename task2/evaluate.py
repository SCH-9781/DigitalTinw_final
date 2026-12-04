"""Task 2 성공률(SR) 측정.

예) python evaluate.py --twin placeholder --tasks alpha beta --models nominal AB ABC --seeds 10 --video 2
seed 0..N-1 은 모든 팀원 트윈에서 같은 목표 위치·시작 자세를 만든다.
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np

from control import IKController
from env import Task2Env
from policies import POLICIES
from probe import planner_coefs
from twin import load_twin

HERE = Path(__file__).resolve().parent


def run_episode(env, policy, ctl, seed, record=False):
    obs = env.reset(seed)
    env.record = record
    policy.reset(env, obs)
    ctl.reset(env.q_arm())
    t_max = policy.plan.t_end + 3.0
    while env.t < t_max:
        p, v, R, grip = policy.command(env.t)
        u = ctl.step(p, v, R, env.dt)
        env.step(np.r_[u, grip])
        if env.t > policy.plan.t_end and env.settled():
            break
    res = env.result()
    res.update(seed=seed, plan=policy.info, t_end=env.t)
    if env.task == "beta":
        res["release_t_plan"] = policy.release_t
    return res


def save_video(frames, path, fps=30):
    import imageio.v2 as imageio
    imageio.mimsave(path, frames, fps=fps, macro_block_size=8)


def save_strip(frames, path, n=6):
    from PIL import Image
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    imgs = [frames[i] for i in idx]
    rows = [np.hstack(imgs[:n // 2]), np.hstack(imgs[n // 2:])]
    Image.fromarray(np.vstack(rows)).save(path)


def summarize(rows):
    sr = np.mean([r["success"] for r in rows])
    out = dict(SR=float(sr), n=len(rows))
    if "err" in rows[0]:
        e = np.array([r["err"] for r in rows]) * 100
        a = np.array([r["err_along"] for r in rows if r["err_along"] is not None]) * 100
        out.update(err_cm_mean=float(e.mean()), err_cm_std=float(e.std()),
                   along_cm_mean=float(a.mean()), along_cm_std=float(a.std()))
    else:
        hit = [r for r in rows if r["second_impact"] is not None]
        e = np.array([r["second_impact_err"] for r in hit]) * 100
        a = np.array([r["second_impact"][1] - r["goal"][1] for r in hit]) * 100   # 던진 방향(+y) 성분
        out.update(impact_err_cm_mean=float(e.mean()) if len(e) else None,
                   impact_err_cm_std=float(e.std()) if len(e) else None,
                   along_cm_mean=float(a.mean()) if len(a) else None,
                   along_cm_std=float(a.std()) if len(a) else None,
                   in_basket=float(np.mean([r["in_basket"] for r in rows])),
                   one_bounce=float(np.mean([r["one_bounce"] for r in rows])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin", default="placeholder")
    ap.add_argument("--tasks", nargs="+", default=["alpha", "beta"])
    ap.add_argument("--models", nargs="+", default=["nominal", "AB", "ABC"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--video", type=int, default=0, help="앞쪽 seed 몇 개를 영상으로 남길지")
    ap.add_argument("--cam", default="overview")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    twin = load_twin(args.twin)
    out = Path(args.out) if args.out else HERE / "runs" / f"{twin['name']}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    coefs, meas = planner_coefs(twin)
    print(f"twin={twin['name']}  probe: " + ", ".join(f"{k}={v:.3f}" for k, v in meas.items()))

    summary = {"twin": twin, "probe": meas, "coefs": coefs, "results": {}}
    for task in args.tasks:
        env = Task2Env(task, twin, render=args.cam if args.video else None)
        ctl = IKController(env.model)
        for name in args.models:
            policy = POLICIES[task](coefs[name])
            rows = []
            for s in range(args.seeds):
                rec = s < args.video
                r = run_episode(env, policy, ctl, s, record=rec)
                rows.append(r)
                if rec and env.frames:
                    stem = out / f"{task}_{name}_seed{s}"
                    save_video(env.frames, f"{stem}.mp4")
                    save_strip(env.frames, f"{stem}.png")
            sm = summarize(rows)
            summary["results"][f"{task}/{name}"] = dict(summary=sm, episodes=rows)
            extra = (f"err {sm['err_cm_mean']:.1f}±{sm['err_cm_std']:.1f} cm (진행방향 {sm['along_cm_mean']:+.1f})"
                     if task == "alpha" else
                     f"2번째 착지 오차 {sm['impact_err_cm_mean']:.1f}±{sm['impact_err_cm_std']:.1f} cm "
                     f"(진행방향 {sm['along_cm_mean']:+.1f}), "
                     f"바구니 {sm['in_basket']:.0%}, 1회 튐 {sm['one_bounce']:.0%}"
                     if sm["impact_err_cm_mean"] is not None else "")
            print(f"{task:5s} {name:8s} SR {sm['SR']:.0%} ({sm['n']}회)  {extra}")
        env.close()
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float),
                                      encoding="utf-8")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
