#!/usr/bin/env python3
"""Remove the linear pupil-diameter component and rescore speed levels.

Pupil diameter is Schröder's arousal measure. It is interpolated onto the
calcium clock and is not smoothed with the running trace. Each neuron of the
already cleaned fluorescence is residualized on an intercept and a z-scored
pupil. The same 30 highest-variance neurons are then scored against the five
speed levels, before and after that residual.

A column that is a copy of the pupil must lose its pupil correlation. A
column that follows speed level and not pupil must keep it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from score_stimulus_epochs import (
    EPOCHS,
    N_MAP,
    clean_calcium,
    crop_interval,
    load_npy,
    map_strength,
    session_dirs,
    short_name,
    spearman,
    speed_levels,
)


def align_pupil(session: Path, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diameter = load_npy(session / "eye.diameter.npy").ravel()
    pupil_times = load_npy(session / "eye.timestamps.npy").ravel()
    finite = np.isfinite(diameter)
    if finite.sum() < 8:
        raise ValueError(f"no finite pupil in {session}")
    order = np.argsort(pupil_times)
    pupil_times = pupil_times[order]
    diameter = diameter[order]
    finite = finite[order]
    values = np.interp(times, pupil_times[finite], diameter[finite])
    nearest = np.searchsorted(pupil_times, times, side="left")
    nearest = np.clip(nearest, 1, pupil_times.size - 1)
    left = nearest - 1
    use_right = np.abs(pupil_times[nearest] - times) < np.abs(pupil_times[left] - times)
    nearest = np.where(use_right, nearest, left)
    good = finite[nearest] & (np.abs(pupil_times[nearest] - times) <= 0.05)
    low, high = np.percentile(values[good], [1, 99])
    values = np.clip(values, low, high)
    return values, good


def residualize(activity: np.ndarray, pupil: np.ndarray, good: np.ndarray) -> tuple[np.ndarray, float]:
    usable = good & np.isfinite(pupil) & np.all(np.isfinite(activity), axis=1)
    center = float(np.mean(pupil[usable]))
    scale = float(np.std(pupil[usable]))
    if scale < 1e-8:
        return activity.copy(), 0.0
    z = (pupil - center) / scale
    design = np.column_stack((np.ones(usable.sum()), z[usable]))
    beta, *_ = np.linalg.lstsq(design, activity[usable], rcond=None)
    prediction = beta[0] + z[:, None] * beta[1]
    residual = activity - prediction
    observed = activity[usable]
    fitted = design @ beta
    ss_total = np.sum((observed - observed.mean(axis=0)) ** 2, axis=0)
    ss_left = np.sum((observed - fitted) ** 2, axis=0)
    valid = ss_total > 1e-12
    r2 = 1.0 - ss_left[valid] / ss_total[valid]
    return residual, float(np.mean(r2)) if r2.size else 0.0


def assert_residual_removes_pupil_only() -> None:
    time = np.arange(500, dtype=float)
    pupil = np.sin(2 * np.pi * time / 11)
    level = ((np.arange(500) % 40) > 20).astype(float)
    level = level - pupil * np.dot(pupil, level) / np.dot(pupil, pupil)
    noise = np.random.default_rng(0).normal(scale=0.01, size=(500, 2))
    activity = np.column_stack((pupil, level)) + noise
    residual, mean_r2 = residualize(activity, pupil, np.ones(500, dtype=bool))
    pupil_left = abs(float(np.corrcoef(residual[:, 0], pupil)[0, 1]))
    level_kept = float(np.corrcoef(residual[:, 1], level)[0, 1])
    print(
        f"Pupil residual self-check: leftover r={pupil_left:.3f} "
        f"level r={level_kept:.3f} mean R2={mean_r2:.3f}",
        flush=True,
    )
    if pupil_left > 0.05 or level_kept < 0.95 or mean_r2 < 0.4:
        raise SystemExit("PUPIL_RESIDUAL self-check failed")
    print("PUPIL_RESIDUAL self-check PASS", flush=True)


def load_epoch(session: Path, epoch: str):
    names = {
        "gratings": "_ss_recordings.gratings_intervals.npy",
        "gray": "_ss_recordings.grayScreen_intervals.npy",
        "sparse": "_ss_recordings.sparseNoise_intervals.npy",
    }
    interval_path = session / names[epoch]
    if not interval_path.is_file() or not (session / "eye.diameter.npy").is_file():
        return None
    dff = load_npy(session / "_ss_2pCalcium.dff.npy")
    timestamps = load_npy(session / "_ss_2pCalcium.timestamps.npy").ravel()
    if dff.shape[0] != timestamps.size and dff.shape[1] == timestamps.size:
        dff = dff.T
    times, activity = crop_interval(timestamps, dff, load_npy(interval_path))
    if times.size < 64:
        return None
    running_times = load_npy(session / "_ss_running.timestamps.npy").ravel()
    running_speed = load_npy(session / "_ss_running.speed.npy").ravel()
    order = np.argsort(running_times)
    speed = np.interp(times, running_times[order], running_speed[order])
    pupil, good = align_pupil(session, times)
    dt = float(np.median(np.diff(times)))
    return activity, speed_levels(speed), dt, pupil, good


def score_matrix(activity: np.ndarray, level: np.ndarray, keep: np.ndarray) -> tuple[float, float]:
    mean_rho = spearman(np.nanmean(activity, axis=1), level.astype(float))
    map_rho, _, _ = map_strength(activity[:, keep], level)
    return mean_rho, map_rho


def save_figure(path: Path, rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = []
    for row in rows:
        if row["name"] not in names:
            names.append(row["name"])
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    for axis, epoch in zip(axes, EPOCHS):
        subset = [row for row in rows if row["epoch"] == epoch]
        order = [names.index(row["name"]) for row in subset]
        x = np.arange(len(subset))
        before = [row["map_before"] for row in subset]
        after = [row["map_after"] for row in subset]
        axis.bar(x - 0.15, before, 0.3, label="cleaned")
        axis.bar(x + 0.15, after, 0.3, label="pupil removed")
        axis.axhline(0, color="black", linewidth=0.6)
        axis.set_xticks(x)
        axis.set_xticklabels([subset[i]["name"] for i in range(len(subset))], rotation=60, ha="right", fontsize=7)
        axis.set_title(epoch)
        axis.grid(axis="y", alpha=0.3)
        del order
    axes[0].set_ylabel("Spearman rho, map vs speed level")
    axes[0].legend(fontsize=8)
    figure.suptitle("Correlation map after removing linear pupil diameter")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> int:
    assert_residual_removes_pupil_only()
    rows = []
    lines = []
    for session in session_dirs():
        name = short_name(session)
        for epoch in EPOCHS:
            loaded = load_epoch(session, epoch)
            if loaded is None:
                continue
            activity, level, dt, pupil, good = loaded
            cleaned, _ = clean_calcium(activity, dt)
            variance = np.nanvar(activity, axis=0)
            keep = np.argsort(variance)[::-1][: min(N_MAP, variance.size)]
            mean_before, map_before = score_matrix(cleaned, level, keep)
            residual, mean_r2 = residualize(cleaned, pupil, good)
            _, mean_trace_r2 = residualize(np.nanmean(cleaned, axis=1)[:, None], pupil, good)
            mean_after, map_after = score_matrix(residual, level, keep)
            pupil_rho = spearman(pupil[good], level[good].astype(float))
            line = (
                f"{name}  {epoch:8}  pupil good={good.mean():.3f}  "
                f"rho(pupil,level)={pupil_rho:.3f}  cell R2={mean_r2:.3f}  "\
                f"mean-trace R2={mean_trace_r2:.3f}  "
                f"rho(mean) {mean_before:.3f} -> {mean_after:.3f}  "
                f"rho(map) {map_before:.3f} -> {map_after:.3f}"
            )
            print(line, flush=True)
            lines.append(line)
            rows.append(
                {
                    "name": name,
                    "epoch": epoch,
                    "map_before": map_before,
                    "map_after": map_after,
                }
            )
    figure = Path(os.environ.get("MOTION_PUPIL_PNG", "/opt/cursor/artifacts/pupil_residual.png"))
    save_figure(figure, rows)
    Path("/opt/cursor/artifacts/pupil_residual.log").write_text("\n".join(lines) + "\n")
    print(f"Figure: {figure}", flush=True)
    print("PUPIL_RESIDUAL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
