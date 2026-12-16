#!/usr/bin/env python
"""Check inhand_policy.py against the simulator recording in a policy bundle.

  python scripts/sim2real/check_parity.py data/policies/inhand_sim2real_v3

For every env and step whose last 4 steps had no reset, the observation is rebuilt
from the recorded raw quantities (joint positions, commanded target, object pose,
goal) and compared with the simulator's; the numpy actor is compared with the
checkpoint's actions; and the target pipeline is replayed from the actions.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inhand_policy import Bundle, InHandController, NumpyActor  # noqa: E402


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/policies/inhand_sim2real_v3")
    b = Bundle.load(folder)
    r = np.load(folder / "parity.npz")
    obs, act = r["obs"], r["action"]                      # (T+1, N, 253), (T, N, 22)
    q, tgt, pos, quat, goal = r["joint_pos"], r["hand_target"], r["obj_pos"], r["obj_quat"], r["goal_quat"]
    reset, settling = r["reset"], r["settling"]
    T, N = act.shape[:2]
    ctl = InHandController(b)
    actor = NumpyActor(b)

    # actor
    a_np = actor(obs[:T].reshape(-1, obs.shape[-1])).reshape(act.shape)
    da = np.abs(a_np - act)
    print(f"actor: max |numpy - checkpoint| = {da.max():.2e} over {T * N} observations")

    # observations: obs[t+1] from the raw values recorded after steps t-3..t
    errs, n = [], 0
    for t in range(3, T):
        for e in range(N):
            if reset[t - 3:t + 1, e].any():
                continue
            ctl.target = tgt[t - 3, e]
            ctl.reset(q[t - 3, e], tgt[t - 3, e])
            for k in (t - 2, t - 1, t):
                ctl.target = tgt[k, e]
                ctl.push(q[k, e])
            o = ctl.observation(pos[t, e], quat[t, e], goal[t, e])
            errs.append(np.abs(o - obs[t + 1, e]).max())
            n += 1
    errs = np.array(errs)
    print(f"observation: {n} checked, max abs error {errs.max():.2e}, p99 {np.percentile(errs, 99):.2e}")

    # target pipeline: target[t] = EMA(target[t-1], action[t]) unless settling
    terr = []
    for t in range(1, T):
        for e in range(N):
            if reset[t - 1:t + 1, e].any():
                continue
            ctl.target = tgt[t - 1, e].astype(np.float64)
            new = ctl.action_to_target(act[t, e], hold=bool(settling[t, e]))
            terr.append(np.abs(new - tgt[t, e]).max())
    terr = np.array(terr)
    print(f"targets: {len(terr)} checked, max abs error {terr.max():.2e} rad")

    ok = da.max() < 1e-4 and errs.max() < 1e-4 and terr.max() < 1e-5
    print("PARITY OK" if ok else "PARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
