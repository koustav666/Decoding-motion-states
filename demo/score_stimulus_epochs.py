#!/usr/bin/env python3
"""Score five speed levels in gratings, gray screen, and sparse noise.

Same fluorescence cleanup and same ordinal speed bands as
demo/clean_gray_screen.m. Running speed is not filtered. The map uses the
30 highest-variance neurons, a half-window of 8 samples, and a stride of 4.

The gray-screen crop is also compared with Schröder's per-cell running
correlations (_ss_corrsRunning.rhosGrayScreen and the null array). That is
a sanity check, not a new decoding result.

When the gratings block still tracks speed, SS044/2015-04-28 grating trials
are split by large versus small pupil at each direction.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "data" / "notebooks"
EPOCHS = ("gratings", "gray", "sparse")
HALF = 8
STRIDE = 4
N_MAP = 30
# Published gray-screen raw mean Spearman for SS044/2015-04-28.
SS044_GRAY_RAW_MEAN = 0.635


def load_npy(path: Path) -> np.ndarray:
    return np.load(path)


def crop_interval(timestamps: np.ndarray, values: np.ndarray, interval: np.ndarray):
    start, stop = float(interval.reshape(-1)[0]), float(interval.reshape(-1)[1])
    keep = (timestamps > start) & (timestamps < stop)
    if values.ndim == 1:
        return timestamps[keep], values[keep]
    return timestamps[keep], values[keep]


def speed_levels(speed: np.ndarray) -> np.ndarray:
    level = np.ones(speed.shape, dtype=int)
    level[speed >= 2] = 2
    level[speed >= 10] = 3
    level[speed >= 20] = 4
    level[speed >= 35] = 5
    return level


def tied_rank(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float).ravel()
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    rank = np.empty(values.size, dtype=float)
    index = 0
    while index < values.size:
        end = index
        while end + 1 < values.size and sorted_values[end + 1] == sorted_values[index]:
            end += 1
        # Average of the 1-based ranks, matching clean_gray_screen.m.
        rank[order[index : end + 1]] = 0.5 * ((index + 1) + (end + 1))
        index = end + 1
    return rank


def spearman(left: np.ndarray, right: np.ndarray) -> float:
    valid = np.isfinite(left) & np.isfinite(right)
    if valid.sum() < 8:
        return float("nan")
    return float(np.corrcoef(tied_rank(left[valid]), tied_rank(right[valid]))[0, 1])


def clean_calcium(activity: np.ndarray, dt: float) -> tuple[np.ndarray, float]:
    """Degree-2 detrend, 8-MAD clip, then a 1 Hz zero-phase low-pass."""
    n_time, n_cells = activity.shape
    cleaned = np.array(activity, dtype=float, copy=True)
    x = np.linspace(0.0, 1.0, n_time)
    basis = np.column_stack((x ** 2, x, np.ones(n_time)))
    n_clip = 0
    n_finite = 0
    for neuron in range(n_cells):
        column = cleaned[:, neuron]
        finite = np.isfinite(column)
        n_finite += int(finite.sum())
        if finite.sum() < 8:
            cleaned[:, neuron] = 0.0
            continue
        if not finite.all():
            column[~finite] = np.interp(
                np.flatnonzero(~finite), np.flatnonzero(finite), column[finite]
            )
        beta, *_ = np.linalg.lstsq(basis[finite], activity[finite, neuron], rcond=None)
        column = column - basis @ beta
        center = np.median(column)
        scale = 1.4826 * np.median(np.abs(column - center))
        if scale < 1e-8:
            scale = 1.0
        limit = 8.0 * scale
        clipped = (column > center + limit) | (column < center - limit)
        n_clip += int(clipped.sum())
        column = np.clip(column, center - limit, center + limit)
        cleaned[:, neuron] = column
    fs = 1.0 / dt
    cutoff = min(1.0, 0.4 * fs)
    b, a = butter(2, cutoff / (fs / 2.0), btype="low")
    cleaned = filtfilt(b, a, cleaned, axis=0)
    return cleaned, n_clip / max(n_finite, 1)


def map_strength(activity: np.ndarray, level: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    n_time = activity.shape[0]
    centers = np.arange(HALF, n_time - HALF, STRIDE)
    strength = np.empty(centers.size, dtype=float)
    for index, center in enumerate(centers):
        window = activity[center - HALF : center + HALF + 1]
        if window.shape[0] < 3 or not np.isfinite(window).all():
            strength[index] = np.nan
            continue
        corr = np.corrcoef(window, rowvar=False)
        off = corr[~np.eye(corr.shape[0], dtype=bool)]
        strength[index] = np.nanmean(np.abs(off))
    labels = level[centers]
    rho = spearman(strength, labels.astype(float))
    by_level = np.full(5, np.nan)
    counts = np.zeros(5, dtype=int)
    for band in range(1, 6):
        hit = labels == band
        counts[band - 1] = int(hit.sum())
        if hit.any():
            by_level[band - 1] = np.nanmean(strength[hit])
    return rho, by_level, counts


def score_block(activity: np.ndarray, level: np.ndarray, dt: float) -> dict:
    cleaned, clip_fraction = clean_calcium(activity, dt)
    variance = np.nanvar(activity, axis=0)
    order = np.argsort(variance)[::-1]
    keep = order[: min(N_MAP, order.size)]
    raw_map, _, _ = map_strength(activity[:, keep], level)
    clean_map, _, _ = map_strength(cleaned[:, keep], level)
    return {
        "r_mean_raw": spearman(np.nanmean(activity, axis=1), level.astype(float)),
        "r_mean_clean": spearman(np.nanmean(cleaned, axis=1), level.astype(float)),
        "r_map_raw": raw_map,
        "r_map_clean": clean_map,
        "clip_fraction": clip_fraction,
        "counts": np.bincount(level, minlength=6)[1:6],
    }


def prepare_epoch(session: Path, epoch: str):
    names = {
        "gratings": "_ss_recordings.gratings_intervals.npy",
        "gray": "_ss_recordings.grayScreen_intervals.npy",
        "sparse": "_ss_recordings.sparseNoise_intervals.npy",
    }
    interval_path = session / names[epoch]
    if not interval_path.is_file():
        return None
    dff = load_npy(session / "_ss_2pCalcium.dff.npy")
    timestamps = load_npy(session / "_ss_2pCalcium.timestamps.npy").ravel()
    if dff.shape[0] != timestamps.size and dff.shape[1] == timestamps.size:
        dff = dff.T
    interval = load_npy(interval_path)
    times, activity = crop_interval(timestamps, dff, interval)
    if times.size < 64:
        return None
    running_times = load_npy(session / "_ss_running.timestamps.npy").ravel()
    running_speed = load_npy(session / "_ss_running.speed.npy").ravel()
    order = np.argsort(running_times)
    speed = np.interp(times, running_times[order], running_speed[order])
    dt = float(np.median(np.diff(times)))
    return activity, speed_levels(speed), dt


def session_dirs() -> list[Path]:
    found = sorted(NOTEBOOKS.glob("SS*/2015-*/001"))
    return [path for path in found if (path / "_ss_2pCalcium.dff.npy").is_file()]


def short_name(session: Path) -> str:
    return f"{session.parents[1].name}/{session.parent.name}"


def schroeder_check(session: Path, our_raw_mean: float) -> str:
    rho_path = session / "_ss_corrsRunning.rhosGrayScreen.npy"
    null_path = session / "_ss_corrsRunning.nullRhosGrayScreen.npy"
    if not rho_path.is_file() or not null_path.is_file():
        return "no gray-screen correlation file"
    rho = load_npy(rho_path).ravel()
    null = load_npy(null_path)
    if null.ndim == 1:
        null = null.reshape(-1, 1)
    gate = np.percentile(null, 95, axis=1)
    above = float(np.mean(rho > gate))
    median_rho = float(np.median(rho))
    if abs(median_rho) < 0.05:
        relation = "median near zero"
    elif np.sign(median_rho) == np.sign(our_raw_mean):
        relation = "same sign"
    else:
        relation = "SIGN DIFFERS"
    return (
        f"median cell rho={median_rho:.3f}  frac>null95={above:.3f}  "
        f"our raw mean rho={our_raw_mean:.3f}  {relation}"
    )


def pupil_split(session: Path) -> list[str]:
    amplitudes = load_npy(session / "_ss_gratingTrials.amplitudes.npy")
    pupil = load_npy(session / "_ss_gratingTrials.largePupil.npy").astype(bool)
    directions = load_npy(session / "_ss_gratingID.directions.npy").ravel()
    used = directions[np.isfinite(directions)]
    if used.size != amplitudes.shape[0]:
        used = used[: amplitudes.shape[0]]
    lines = []
    deltas = []
    for index, direction in enumerate(used):
        large = amplitudes[index][pupil[index]]
        small = amplitudes[index][~pupil[index]]
        large_mean = np.nanmean(large) if np.isfinite(large).any() else np.nan
        small_mean = np.nanmean(small) if np.isfinite(small).any() else np.nan
        delta = large_mean - small_mean
        deltas.append(delta)
        lines.append(
            f"  {direction:6.0f} deg  large n={int(pupil[index].sum()):2d} "
            f"mean={large_mean:7.3f}  small n={int((~pupil[index]).sum()):2d} "
            f"mean={small_mean:7.3f}  delta={delta:7.3f}"
        )
    finite = np.asarray(deltas, dtype=float)
    finite = finite[np.isfinite(finite)]
    lines.append(
        f"  median delta (large - small) = {np.median(finite):.3f}  "
        f"directions with large>small = {int(np.sum(finite > 0))}/{finite.size}"
    )
    return lines


def save_figure(path: Path, names: list[str], table: dict[str, dict[str, float]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = ("gratings", "gray", "sparse")
    x = np.arange(len(names))
    width = 0.25
    figure, axis = plt.subplots(figsize=(12, 5.2))
    for offset, epoch in enumerate(epochs):
        values = [table[name][epoch] for name in names]
        axis.bar(x + (offset - 1) * width, values, width, label=epoch)
    axis.axhline(0, color="black", linewidth=0.6)
    axis.set_xticks(x)
    axis.set_xticklabels(names, rotation=25, ha="right")
    axis.set_ylabel("Spearman rho, cleaned map vs speed level")
    axis.set_title("Correlation map versus five speed levels, by stimulus epoch")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> int:
    names = []
    cleaned_map = {}
    log_lines = []
    gratings_track = False
    ss044 = None
    for session in session_dirs():
        name = short_name(session)
        names.append(name)
        cleaned_map[name] = {}
        gray_raw = float("nan")
        for epoch in EPOCHS:
            prepared = prepare_epoch(session, epoch)
            if prepared is None:
                cleaned_map[name][epoch] = float("nan")
                log_lines.append(f"{name}  {epoch:8}  absent")
                continue
            activity, level, dt = prepared
            scored = score_block(activity, level, dt)
            cleaned_map[name][epoch] = scored["r_map_clean"]
            counts = " ".join(str(int(value)) for value in scored["counts"])
            line = (
                f"{name}  {epoch:8}  counts [{counts}]  "
                f"rho(mean) {scored['r_mean_raw']:.3f} -> {scored['r_mean_clean']:.3f}  "
                f"rho(map) {scored['r_map_raw']:.3f} -> {scored['r_map_clean']:.3f}"
            )
            log_lines.append(line)
            print(line, flush=True)
            if epoch == "gray":
                gray_raw = scored["r_mean_raw"]
                if name == "SS044/2015-04-28":
                    gap = abs(gray_raw - SS044_GRAY_RAW_MEAN)
                    if gap > 0.02:
                        raise SystemExit(
                            f"SS044 gray raw mean rho {gray_raw:.3f} "
                            f"disagrees with published {SS044_GRAY_RAW_MEAN:.3f}"
                        )
                    print(f"SS044 gray raw mean matches published value (gap {gap:.3f})", flush=True)
            if epoch == "gratings" and name == "SS044/2015-04-28":
                ss044 = session
                gratings_track = abs(scored["r_map_clean"]) >= 0.15 or abs(scored["r_mean_clean"]) >= 0.15
        if np.isfinite(gray_raw):
            check = schroeder_check(session, gray_raw)
            log_lines.append(f"{name}  schroeder gray  {check}")
            print(f"{name}  schroeder gray  {check}", flush=True)

    if gratings_track and ss044 is not None:
        print("SS044/2015-04-28 pupil split at fixed grating direction", flush=True)
        log_lines.append("SS044/2015-04-28 pupil split at fixed grating direction")
        for line in pupil_split(ss044):
            print(line, flush=True)
            log_lines.append(line)
    else:
        note = "SS044 gratings block does not track speed; pupil split skipped"
        print(note, flush=True)
        log_lines.append(note)

    figure = Path(os.environ.get("MOTION_EPOCH_PNG", "/opt/cursor/artifacts/stimulus_epochs.png"))
    save_figure(figure, names, cleaned_map)
    log_path = Path("/opt/cursor/artifacts/stimulus_epochs.log")
    log_path.write_text("\n".join(log_lines) + "\n")
    print(f"Figure: {figure}", flush=True)
    print("STIMULUS_EPOCHS DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
