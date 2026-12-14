"""Launch the live Streamlit dashboard and capture screenshots of the current UI via Chrome CDP."""

import asyncio
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request
import websockets

from backend.config import PROJECT_ROOT, SCREENSHOTS_DIR


BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]

SECTIONS_TO_CAPTURE = [
    ("01_gpu_dashboard.png", "Dashboard"),
    ("02_project_demo.png", "Project Demo"),
    ("03_model_explorer.png", "Model Explorer"),
    ("04_scheduler_configuration.png", "Scheduler Configuration"),
    ("05_performance_analysis.png", "Performance Analysis"),
    ("06_fairness_analysis.png", "Fairness Analysis"),
    ("07_experiment_history.png", "Experiment History"),
    ("08_hardware_information.png", "Hardware Information"),
    ("09_review_preparation.png", "Review Preparation"),
]


def find_browser() -> Path:
    for p in BROWSER_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("Neither Chrome nor Edge executable was found.")


def wait_for_http(url: str, timeout_sec: float = 45.0) -> str:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return resp.read().decode("utf-8", errors="ignore")
        except Exception:
            time.sleep(0.4)
    raise TimeoutError(f"Service at {url} did not respond within {timeout_sec}s.")


async def cdp_capture_all(ws_url: str, base_url: str) -> None:
    msg_id = 0

    async def send_cmd(ws, method: str, params: dict | None = None) -> dict:
        nonlocal msg_id
        msg_id += 1
        cid = msg_id
        await ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            raw = await ws.recv()
            data = json.loads(raw)
            if data.get("id") == cid:
                return data

    async with websockets.connect(ws_url, max_size=50 * 1024 * 1024) as ws:
        await send_cmd(ws, "Page.enable")
        await send_cmd(
            ws,
            "Emulation.setDeviceMetricsOverride",
            {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False},
        )

        # Initial load to trigger @st.cache_resource OpenVINO GPU compilation once
        await send_cmd(ws, "Page.navigate", {"url": base_url})
        await asyncio.sleep(9.0)

        for filename, section in SECTIONS_TO_CAPTURE:
            await send_cmd(
                ws,
                "Runtime.evaluate",
                {
                    "expression": f"""(() => {{
                        const btns = Array.from(document.querySelectorAll('section[data-testid="stSidebar"] button'));
                        const target = btns.find(b => b.innerText.trim() === {json.dumps(section)});
                        if (target) target.click();
                    }})()""",
                },
            )
            await asyncio.sleep(3.5)

            shot = await send_cmd(ws, "Page.captureScreenshot", {"format": "png"})
            img_bytes = base64.b64decode(shot["result"]["data"])
            out_path = SCREENSHOTS_DIR / filename
            out_path.write_bytes(img_bytes)
            print(f"Captured {filename} ({len(img_bytes)} bytes)")


def main() -> None:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    browser = find_browser()
    st_port = 8512
    cdp_port = 9223
    base_url = f"http://127.0.0.1:{st_port}"

    st_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "dashboard/app.py",
            "--server.port",
            str(st_port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    tmp_profile = tempfile.mkdtemp(prefix="cdp_profile_")
    browser_proc = subprocess.Popen(
        [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={tmp_profile}",
            "about:blank",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        wait_for_http(f"{base_url}/_stcore/health", timeout_sec=45.0)
        targets_raw = wait_for_http(f"http://127.0.0.1:{cdp_port}/json", timeout_sec=20.0)
        targets = json.loads(targets_raw)
        page_target = next(t for t in targets if t.get("type") == "page")
        asyncio.run(cdp_capture_all(page_target["webSocketDebuggerUrl"], base_url))
    finally:
        browser_proc.terminate()
        st_proc.terminate()
        for p in (browser_proc, st_proc):
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
