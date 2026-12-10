"""Local PLE Protocol v1 WebSocket smoke test simulating the PLE evaluator."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import websockets


async def run_smoke_client(port: int, workdir: Path) -> None:
    uri = f"ws://127.0.0.1:{port}"
    # Retry until serve.py binds
    ws = None
    for _ in range(40):
        try:
            ws = await websockets.connect(uri)
            break
        except Exception:
            await asyncio.sleep(0.25)
    assert ws is not None, f"serve.py did not bind to port {port} in time"

    try:
        task_frame = {
            "type": "task",
            "protocol": 1,
            "session": "smoke-session-001",
            "instruction": (
                "Inspect the engineering spec in spec.md, run a unit/clash check, "
                "and write a short summary to deliverables/smoke_ok.txt."
            ),
            "workdir": str(workdir),
            "limits": {
                "agent_timeout_sec": 120,
                "exec_timeout_sec": 30,
                "max_output_bytes": 100000,
                "max_write_bytes": 1000000,
            },
            "mcp_servers": [],
        }
        await ws.send(json.dumps(task_frame))

        done_msg = None
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "exec":
                proc = subprocess.run(
                    msg["command"],
                    shell=True,
                    cwd=str(workdir),
                    text=True,
                    capture_output=True,
                )
                await ws.send(
                    json.dumps(
                        {
                            "type": "result",
                            "id": msg["id"],
                            "ok": True,
                            "exit_code": proc.returncode,
                            "output": (proc.stdout or "") + (proc.stderr or ""),
                            "truncated": False,
                            "timed_out": False,
                        }
                    )
                )
            elif mtype == "read_file":
                target = (workdir / msg["path"]).resolve()
                if target.exists():
                    b = target.read_bytes()
                    await ws.send(
                        json.dumps(
                            {
                                "type": "result",
                                "id": msg["id"],
                                "ok": True,
                                "content_b64": base64.b64encode(b).decode("ascii"),
                                "size": len(b),
                                "truncated": False,
                            }
                        )
                    )
                else:
                    await ws.send(
                        json.dumps({"type": "result", "id": msg["id"], "ok": False, "error": "Not found"})
                    )
            elif mtype == "write_file":
                target = (workdir / msg["path"]).resolve()
                target.parent.mkdir(parents=True, exist_ok=True)
                raw_bytes = base64.b64decode(msg["content_b64"])
                target.write_bytes(raw_bytes)
                await ws.send(
                    json.dumps({"type": "result", "id": msg["id"], "ok": True, "size": len(raw_bytes)})
                )
            elif mtype == "done":
                done_msg = msg
                break
            elif mtype == "error":
                raise AssertionError(f"Smoke test received error frame: {msg}")

        assert done_msg is not None, "Did not receive done frame"
        print("[SMOKE PASS] Received done frame:", done_msg["final_message"][:160])
    finally:
        await ws.close()


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        workdir = tmp_dir / "task_workdir"
        workdir.mkdir()
        (workdir / "spec.md").write_text(
            "# Project Spec\nSheet M-201: Chilled water flow = 140 GPM.\nCode: ASHRAE 90.1.\n",
            encoding="utf-8",
        )
        env = dict(os.environ)
        env["PORT"] = "18765"
        env["MODEL_API"] = "mock/ple-deterministic"
        env["PLE_STATE_DIR"] = str(tmp_dir / "state")
        env["PLE_ENABLE_TELEMETRY"] = "false"

        proc = subprocess.Popen(
            [sys.executable, str(repo_root / "serve.py")],
            cwd=str(repo_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        try:
            asyncio.run(run_smoke_client(18765, workdir))
        finally:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    main()
