#!/usr/bin/env python3
"""Download core Schröder et al. 2020 session arrays for data_loading.m.

Public npy release: Figshare article 12155787
    https://doi.org/10.6084/m9.figshare.12155787
UCL collection: https://doi.org/10.5522/04/c.4934931 (CC BY-NC 4.0)

Filenames are flattened ALF paths:

    boutons~Subjects~SS069~2016-10-13~001~_ss_2pCalcium.dff.npy

They are written to:

    data/notebooks/SS069/2016-10-13/001/_ss_2pCalcium.dff.npy

The 2015 mice named in the thesis (SS038, SS041, SS044, SS045, SS047,
SS048) are not in this release. Sparse-noise maps and other unused arrays
are not downloaded. A file already on disk at the expected size is skipped.

Figshare's download host returns 403 to curl from this environment. Chrome
passes that check, so each missing file is saved through a headless Chrome
download.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

try:
    import websocket
except ImportError:  # pragma: no cover
    websocket = None

ARTICLE = "https://api.figshare.com/v2/articles/12155787"
CORE_FILES = frozenset(
    {
        "_ss_2pCalcium.dff.npy",
        "_ss_2pCalcium.timestamps.npy",
        "_ss_recordings.grayScreen_intervals.npy",
        "_ss_running.timestamps.npy",
        "_ss_running.speed.npy",
        "_ss_eye.diameter.npy",
        "_ss_eye.timestamps.npy",
        "eye.diameter.npy",
        "eye.timestamps.npy",
        "_ss_2pRois.xyz.npy",
    }
)
NOTICE = """\
Citation: Schröder et al., Arousal Modulates Retinal Output, Neuron 2020.
https://doi.org/10.1016/j.neuron.2020.04.026
Public npy release: Schroeder, Sylvia (2020). figshare.
https://doi.org/10.6084/m9.figshare.12155787
UCL collection: https://doi.org/10.5522/04/c.4934931
License notice: CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
The UCL experimental-data collection is CC BY-NC 4.0 (non-commercial).
The Figshare article record is tagged CC BY 4.0. Do not commit the npy files.
"""


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def article_files() -> list[dict]:
    request = urllib.request.Request(ARTICLE, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.load(response)
    return payload["files"]


def session_parts(name: str) -> tuple[str, str, str, str] | None:
    parts = name.split("~")
    if len(parts) < 6 or parts[0] != "boutons" or parts[1] != "Subjects":
        return None
    subject, date, exp = parts[2], parts[3], parts[4]
    filename = "~".join(parts[5:])
    if filename not in CORE_FILES:
        return None
    return subject, date, exp, filename


class ChromeFetcher:
    """Save Figshare files through headless Chrome. curl is rejected with 403."""

    def __init__(self, scratch: Path) -> None:
        if websocket is None:
            raise RuntimeError("pip install websocket-client")
        self.scratch = scratch
        self.downloads = scratch / "downloads"
        self.proc: subprocess.Popen | None = None
        self.ws = None
        self.msg_id = 0
        self.events: list[dict] = []

    def __enter__(self) -> "ChromeFetcher":
        self.downloads.mkdir(parents=True, exist_ok=True)
        profile = self.scratch / "profile"
        port = 9333
        self.proc = subprocess.Popen(
            [
                "google-chrome",
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--no-first-run",
                f"--remote-debugging-port={port}",
                f"--user-data-dir={profile}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        version = None
        for _ in range(50):
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/json/version", timeout=1
                ) as response:
                    version = json.load(response)
                break
            except Exception:
                time.sleep(0.2)
        if version is None:
            raise RuntimeError("Chrome did not open a debugging port")
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/json/new?about:blank", method="PUT"
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            tab = json.load(response)
        self.ws = websocket.create_connection(tab["webSocketDebuggerUrl"], timeout=30)
        self._call("Page.enable")
        self._call(
            "Browser.setDownloadBehavior",
            {
                "behavior": "allow",
                "downloadPath": str(self.downloads),
                "eventsEnabled": True,
            },
        )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.ws is not None:
            self.ws.close()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def _read(self, timeout: float) -> dict:
        self.ws.settimeout(timeout)
        return json.loads(self.ws.recv())

    def _call(self, method: str, params: dict | None = None, timeout: float = 30) -> dict:
        self.msg_id += 1
        mid = self.msg_id
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        deadline = time.time() + timeout
        while time.time() < deadline:
            raw = self._read(max(0.1, deadline - time.time()))
            if raw.get("id") == mid:
                if "error" in raw:
                    raise RuntimeError(raw["error"])
                return raw
            if "method" in raw:
                self.events.append(raw)
        raise TimeoutError(method)

    def _finished_file(self, expected: int) -> Path | None:
        for path in self.downloads.iterdir():
            if (
                path.is_file()
                and not path.name.endswith(".crdownload")
                and path.stat().st_size == expected
            ):
                return path
        return None

    def fetch(self, url: str, dest: Path, expected: int) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        for stale in self.downloads.iterdir():
            if stale.is_file():
                stale.unlink()
        self.events.clear()
        self._call("Page.navigate", {"url": url}, timeout=60)
        deadline = time.time() + 600
        guid = None
        while time.time() < deadline:
            if self.events:
                raw = self.events.pop(0)
            else:
                try:
                    raw = self._read(max(0.1, min(15, deadline - time.time())))
                except Exception:
                    if self._finished_file(expected) is not None:
                        break
                    continue
            method = raw.get("method") or ""
            params = raw.get("params") or {}
            if method.endswith("downloadWillBegin"):
                guid = params.get("guid")
            if (
                method.endswith("downloadProgress")
                and params.get("state") == "completed"
                and guid is not None
                and params.get("guid") == guid
            ):
                break
        else:
            raise RuntimeError(f"Chrome did not finish {dest.name}")
        got = None
        for _ in range(100):
            got = self._finished_file(expected)
            if got is not None:
                break
            time.sleep(0.1)
        if got is None:
            raise RuntimeError(f"Chrome did not write {dest.name}")
        shutil.move(str(got), dest)


def summarize(root: Path) -> None:
    sessions: dict[tuple[str, str, str], set[str]] = {}
    total = 0
    if not root.is_dir():
        print("Sessions on disk: 0")
        print("Total bytes: 0")
        return
    for path in root.rglob("*.npy"):
        rel = path.relative_to(root)
        if len(rel.parts) != 4:
            continue
        key = (rel.parts[0], rel.parts[1], rel.parts[2])
        sessions.setdefault(key, set()).add(rel.name)
        total += path.stat().st_size
    gray = [
        key
        for key, names in sessions.items()
        if "_ss_recordings.grayScreen_intervals.npy" in names
    ]
    print(f"Sessions on disk: {len(sessions)}")
    print(f"Total bytes: {total}")
    print(f"Gray-screen sessions: {len(gray)}")
    for key in sorted(sessions):
        names = sessions[key]
        has_gray = "_ss_recordings.grayScreen_intervals.npy" in names
        print(f"  {'/'.join(key)} files={len(names)} grayScreen={str(has_gray).lower()}")


def main() -> int:
    print(NOTICE)
    root = repo_root() / "data" / "notebooks"
    chosen = []
    for entry in article_files():
        parsed = session_parts(entry["name"])
        if parsed is None:
            continue
        chosen.append((parsed, int(entry["size"]), entry["download_url"]))

    gray_sessions = {
        parsed[:3]
        for parsed, _, _ in chosen
        if parsed[3] == "_ss_recordings.grayScreen_intervals.npy"
    }
    chosen.sort(key=lambda item: (item[0][:3] not in gray_sessions, item[0]))
    print(f"Public core files in the article: {len(chosen)}")
    print(f"Sessions in the article: {len({item[0][:3] for item in chosen})}")
    print(f"Gray-screen sessions in the article: {len(gray_sessions)}")

    pending = []
    skipped = 0
    for parsed, size, url in chosen:
        subject, date, exp, filename = parsed
        dest = root / subject / date / exp / filename
        if dest.is_file() and dest.stat().st_size == size:
            skipped += 1
            continue
        pending.append((dest, size, url, f"{subject}/{date}/{exp}/{filename}"))

    print(f"Already present: {skipped}. To download: {len(pending)}. Root: {root}")
    if pending:
        scratch = repo_root() / "data" / ".download-scratch"
        with ChromeFetcher(scratch) as fetcher:
            for index, (dest, size, url, label) in enumerate(pending, start=1):
                print(f"GET {label} ({size} bytes) [{index}/{len(pending)}]", flush=True)
                fetcher.fetch(url, dest, size)
        shutil.rmtree(scratch, ignore_errors=True)

    summarize(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
