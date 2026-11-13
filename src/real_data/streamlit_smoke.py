"""Start the actual Streamlit server, check its local health endpoint, then stop it."""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen


def run(timeout_seconds=30, *, output_path=None, log_path=None, port=None):
    root = Path(__file__).resolve().parents[2]
    if output_path is not None and Path(output_path).exists():
        raise FileExistsError(f'Refusing to overwrite smoke evidence: {output_path}')
    if log_path is not None and Path(log_path).exists():
        raise FileExistsError(f'Refusing to overwrite smoke log: {log_path}')
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0 if port is None else port))
        port = probe.getsockname()[1]
    command = [sys.executable, "-B", "-m", "streamlit", "run", "app/app.py",
               "--server.headless", "true", "--server.address", "127.0.0.1",
               "--server.port", str(port), "--browser.gatherUsageStats", "false"]
    process = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    health = None
    root_status = None
    started = time.monotonic()
    try:
        while time.monotonic() - started < timeout_seconds:
            if process.poll() is not None:
                raise RuntimeError(f"Streamlit exited before health check (exit {process.returncode})")
            try:
                with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as response:
                    health = response.read().decode("utf-8")
                    if response.status == 200 and health.strip() == "ok":
                        break
            except Exception:
                time.sleep(.25)
        if health is None or health.strip() != "ok":
            raise TimeoutError(f"Streamlit health endpoint did not return ok within {timeout_seconds}s")
        with urlopen(f'http://127.0.0.1:{port}/', timeout=5) as response:
            root_status = response.status
            if root_status != 200:
                raise RuntimeError(f'Streamlit root returned HTTP {root_status}')
    finally:
        process.terminate()
        try:
            logs, _ = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            logs, _ = process.communicate(timeout=5)
        if log_path is not None:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            with Path(log_path).open('x', encoding='utf-8') as stream:
                stream.write(logs)
    result = {"status":"passed", "command":command,
              "health_endpoint":"/_stcore/health", "health_response":health.strip(),
              "local_port":port, "root_http_status":root_status,
              "server_stopped_after_check":process.poll() is not None,
              "log_path":str(log_path) if log_path is not None else None,
              "application_execution":"HTTP health alone does not execute app pages; use Streamlit AppTest separately"}
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with Path(output_path).open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-path')
    parser.add_argument('--log-path')
    parser.add_argument('--port', type=int)
    args = parser.parse_args()
    print(json.dumps(run(output_path=args.output_path, log_path=args.log_path, port=args.port), indent=2))
