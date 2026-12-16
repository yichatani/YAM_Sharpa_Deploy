#!/usr/bin/env python
"""Hand the Sharpa Wave back to the Sharpa app (or the glove).

The hand only accepts commands from its current control source and drops packets from any other.
run_inhand_rotation.py --execute sets the source to SDK; versions before 2026-12-16 left it there on
exit, which locks the app out. This sets the source (default APP) and nothing else: no enable, no
mode change, no joint command.

  python scripts/sim2real/hand_release.py              # -> APP
  python scripts/sim2real/hand_release.py --to GLOVE
  python scripts/sim2real/hand_release.py --show       # only print the current source and mode

Only one SDK client can be connected: quit run_inhand_rotation.py first. If connecting fails while
the app is open, close the app, run this, then open the app again.
"""

import argparse
import sys
import time

sys.path.insert(0, "/opt/sharpa-wave-sdk/python")
import sharpa  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", default="APP", choices=["APP", "GLOVE", "IDLE"])
    ap.add_argument("--serial", default=None)
    ap.add_argument("--show", action="store_true", help="only print the current control source and mode")
    args = ap.parse_args()

    manager = sharpa.SharpaWaveManager.get_instance()
    time.sleep(2)
    sns = list(manager.get_all_device_sn())
    if not sns:
        raise SystemExit("no Sharpa hand found (power / network?)")
    sn = args.serial or sns[0]
    cfg = sharpa.SharpaWaveConfig()
    cfg.disable_tactile = True
    wave = manager.connect(sn, cfg)
    try:
        if not wave.start():
            raise SystemExit("hand failed to start")
        t0 = time.monotonic()
        while not wave.is_hand_ready():
            if time.monotonic() - t0 > 10:
                raise SystemExit("hand not ready")
            time.sleep(0.1)

        def show(tag):
            err_s, src = wave.get_control_source()
            err_m, mode = wave.get_control_mode()
            print(f"[{tag}] {sn}: control source {src.name if err_s.code == 0 else '?'}, "
                  f"mode {mode.name if err_m.code == 0 else '?'}")

        show("now")
        if args.show:
            return
        err = wave.set_control_source(getattr(sharpa.ControlSource, args.to))
        if err.code != 0:
            raise SystemExit(f"set_control_source failed: code={err.code} {err.message}")
        time.sleep(0.2)
        show("after")
    finally:
        try:
            wave.stop()
        finally:
            manager.disconnect_all()


if __name__ == "__main__":
    main()
