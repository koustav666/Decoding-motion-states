#!/usr/bin/env bash
# Hello-world for Decoding-motion-states.
# Builds one small session in the layout data_loading.m expects, then checks
# whether the sliding-window correlation map tracks running versus rest.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAYOUT="${MOTION_LAYOUT_ROOT:-/tmp/motion-state-layout}"
SESSION="$LAYOUT/notebooks/SS038/2015-02-17/001"

mkdir -p "$LAYOUT/repo" "$SESSION"
ln -sfn /opt/dysco/core_functions "$LAYOUT/core_functions"

python3 - "$SESSION" << 'PY'
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
rng = np.random.default_rng(7)
T, N = 320, 20
t = np.arange(T, dtype=np.float64) / 7.5
block = 40
speed = np.zeros(T, dtype=np.float64)
for b in range(T // block):
    if b % 2 == 1:
        speed[b * block:(b + 1) * block] = 8.0
speed = np.clip(speed + rng.normal(0, 0.2, T), 0, None)

# Sliding-window correlation sees cofluctuation inside the window, not a
# constant offset, so running gates a shared fast input.
scale = speed / max(speed.max(), 1e-8)
shared = rng.normal(0, 1, size=T)
activity = rng.normal(0, 0.35, size=(T, N))
for n in range(10):
    activity[:, n] += (1.0 + 0.3 * (n + 1) / 10.0) * scale * shared

np.save(out / "_ss_2pCalcium.dff.npy", activity)
np.save(out / "_ss_2pCalcium.timestamps.npy", t)
np.save(out / "_ss_recordings.grayScreen_intervals.npy", np.array([[t[0] - 0.01, t[-1] + 0.01]]))
np.save(out / "_ss_running.timestamps.npy", t)
np.save(out / "_ss_running.speed.npy", speed)
np.save(out / "eye.timestamps.npy", t)
np.save(out / "eye.diameter.npy", 1.2 + 0.05 * np.sin(t))
np.save(out / "_ss_2pRois.xyz.npy", rng.random((N, 3)))
print(f"Wrote synthetic session to {out}")
PY

export MOTION_DATA_CWD="$LAYOUT/repo"
export MOTION_CHECK_PNG="${MOTION_CHECK_PNG:-/tmp/motion_state_check.png}"
cd "$REPO_ROOT"
octave --no-gui --no-window-system --eval "addpath('$REPO_ROOT/demo'); check_motion_state"
