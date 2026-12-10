"""Standalone CLI entrypoint for running PLE Graph Harness locally on any engineering workspace."""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from pathlib import Path

from ple_harness.agent import LocalWorkspaceBridge, PLEEngineeringAgent, PLEHarnessRuntime
from ple_harness.config import HarnessConfig
from ple_harness.security.sandbox import SecurityGuard


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PLE Graph Harness autonomously against a local engineering folder."
    )
    parser.add_argument("--instruction", required=True, help="Engineering task prompt")
    parser.add_argument("--workdir", default=".", help="Target engineering project workspace")
    parser.add_argument("--model", default=None, help="Override model_api (e.g. google-cloud/gemini-4-hydrogen, mock/ple-deterministic)")
    parser.add_argument("--driver", default=None, help="Agent driver (native, claude-code, gemini-cli, codex, http://...)")
    args = parser.parse_args()

    cfg = HarnessConfig.from_submission_yaml()
    if args.model:
        cfg.model_api = args.model
    if args.driver:
        cfg.agent_driver = args.driver

    runtime = PLEHarnessRuntime(cfg)
    workdir = Path(args.workdir).resolve()
    guard = SecurityGuard([workdir, cfg.state_dir], strict=cfg.strict_sandbox)
    bridge = LocalWorkspaceBridge(workdir, guard)
    agent = PLEEngineeringAgent(runtime, session_id=uuid.uuid4().hex[:10])

    result = asyncio.run(
        agent.solve(
            instruction=args.instruction,
            workdir=str(workdir),
            bridge=bridge,
        )
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
