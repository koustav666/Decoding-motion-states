#!/usr/bin/env python3
"""Extract the thesis sessions from the Schröder SC-neuron release.

Article 12162324, "Two-photon imaging of neurons in mouse superior colliculus".
https://doi.org/10.5522/04/12162324
CC BY-NC 4.0. The zip is the folder the thesis paths were written against:

    SS048/2015-11-09/001/_ss_2pCalcium.dff.npy

A local copy of that zip is often named like

    Cell Press_20250414/12162324/sc neurons 2p/

The arrays data_loading.m reads are extracted into data/notebooks, plus the
grating and sparse-noise intervals and the running-correlation summaries.
Receptive-field maps and tuning curves stay in the zip.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
import zipfile
from pathlib import Path

ZIP_URL = "https://ndownloader.figshare.com/files/24179195"
ZIP_BYTES = 975401138
CORE_FILES = frozenset(
    {
        "_ss_2pCalcium.dff.npy",
        "_ss_2pCalcium.timestamps.npy",
        "_ss_recordings.grayScreen_intervals.npy",
        "_ss_running.timestamps.npy",
        "_ss_running.speed.npy",
        "eye.diameter.npy",
        "eye.timestamps.npy",
        "_ss_eye.diameter.npy",
        "_ss_eye.timestamps.npy",
        "_ss_2pRois.xyz.npy",
        "_ss_recordings.gratings_intervals.npy",
        "_ss_recordings.sparseNoise_intervals.npy",
        "_ss_grating.intervals.npy",
        "_ss_grating._ss_gratingID.npy",
        "_ss_gratingID.directions.npy",
        "_ss_gratingTrials.amplitudes.npy",
        "_ss_gratingTrials.largePupil.npy",
        "_ss_corrsRunning.rhosGratings.npy",
        "_ss_corrsRunning.nullRhosGratings.npy",
        "_ss_corrsRunning.rhosGrayScreen.npy",
        "_ss_corrsRunning.nullRhosGrayScreen.npy",
    }
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def chrome_fetcher():
    spec = importlib.util.spec_from_file_location(
        "fetch_schroeder_sessions",
        repo_root() / "demo" / "fetch_schroeder_sessions.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ChromeFetcher


def ensure_zip(cache: Path) -> Path:
    if cache.is_file() and cache.stat().st_size == ZIP_BYTES:
        print(f"Zip already present: {cache}")
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    scratch = cache.parent / "sc-zip-scratch"
    print(f"GET sc neurons 2p.zip ({ZIP_BYTES} bytes)")
    with chrome_fetcher()(scratch) as fetcher:
        fetcher.fetch(ZIP_URL, cache, ZIP_BYTES)
    shutil.rmtree(scratch, ignore_errors=True)
    return cache


def extract(zip_path: Path, root: Path) -> None:
    written = 0
    skipped = 0
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            parts = info.filename.split("/")
            if len(parts) < 4 or parts[-1] not in CORE_FILES:
                continue
            dest = root.joinpath(*parts)
            if dest.is_file() and dest.stat().st_size == info.file_size:
                skipped += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, dest.open("wb") as target:
                shutil.copyfileobj(source, target)
            written += 1
            print(f"EXTRACT {dest.relative_to(root)}")
    print(f"Wrote {written}, already present {skipped}, root {root}")


def main() -> int:
    root = repo_root()
    cache = root / "data" / ".cache" / "sc-neurons-2p.zip"
    notebooks = root / "data" / "notebooks"
    extract(ensure_zip(cache), notebooks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
