"""트윈 안에서 Task 1 과 같은 실험을 돌려 플래너 계수를 잰다 (Task 1 실측의 대역).

mu : 블록을 바닥에서 v0 로 밀어 놓았을 때 미끄럼 거리 -> v0²/(2 g d)        (실험 A 의 바닥 구간)
e  : 공을 β 와 같은 높이에서 수직 낙하 -> sqrt(튄 높이 / 낙하 높이)          (실험 B)
kt : 같은 높이에서 수평속도를 주고 낙하 -> 튄 뒤 수평속도 / 튀기 전           (실험 C)
"""
import mujoco
import numpy as np

from control import HOME
from env import Task2Env
from policies import GRAV, BetaThrow

FAR = np.array([-1.2, -0.3])    # 로봇·받침대·바구니와 떨어진 바닥


def _fresh(env):
    m, d = env.model, env.data
    mujoco.mj_resetData(m, d)
    d.qpos[env.arm_qadr] = HOME
    d.ctrl[:7] = HOME
    d.ctrl[7] = 255
    return m, d


def measure_mu(env, v0=0.8):
    m, d = _fresh(env)
    h = env.info["block_half"][2]
    d.qpos[env.block_q:env.block_q + 7] = [*FAR, h, 1, 0, 0, 0]
    d.qvel[env.block_d] = v0
    mujoco.mj_forward(m, d)
    x0 = env.block_pos()[0]
    for _ in range(int(3 / env.dt)):
        mujoco.mj_step(m, d)
        if np.linalg.norm(env.block_vel()) < 1e-4:
            break
    dist = env.block_pos()[0] - x0
    return v0 ** 2 / (2 * GRAV * dist)


def drop_ball(env, h, vx=0.0):
    """공 아래면 높이 h 에서 놓는다. (튄 높이, 튀기 전 vx, 튄 뒤 vx) 반환."""
    m, d = _fresh(env)
    R = env.info["ball_radius"]
    d.qpos[env.ball_q:env.ball_q + 7] = [*FAR, R + h, 1, 0, 0, 0]
    d.qvel[env.ball_d] = vx
    mujoco.mj_forward(m, d)
    floor = env.g_floor
    hit, vx_before, vx_after, apex = False, None, None, 0.0
    for _ in range(int(2 / env.dt)):
        vx_prev = env.ball_vel()[0]
        mujoco.mj_step(m, d)
        on_floor = any(floor in c.geom and env.g_ball in c.geom for c in d.contact)
        if on_floor and not hit:
            hit, vx_before = True, vx_prev
        if hit and not on_floor and vx_after is None:
            vx_after = env.ball_vel()[0]
        if vx_after is not None:
            apex = max(apex, env.ball_pos()[2] - R)
            if env.ball_vel()[2] < 0 and on_floor:
                break
    return apex, vx_before, vx_after


def calibrate(twin, v_typ=0.8):
    env = Task2Env("beta", twin)
    h = BetaThrow.H_REL - env.info["ball_radius"]
    mu = measure_mu(env)
    apex, _, _ = drop_ball(env, h)
    e = float(np.sqrt(apex / h))
    _, vb, va = drop_ball(env, h, vx=v_typ)
    kt = float(va / vb)
    return dict(mu=float(mu), e=e, kt=kt)


def planner_coefs(twin):
    from policies import NOMINAL
    meas = calibrate(twin)
    return {
        "nominal": dict(NOMINAL),
        "AB": dict(mu=meas["mu"], e=meas["e"], kt=1.0),
        "ABC": dict(meas),
    }, meas


if __name__ == "__main__":
    import sys
    from twin import load_twin
    print(calibrate(load_twin(sys.argv[1] if len(sys.argv) > 1 else "placeholder")))
