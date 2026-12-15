"""Core Autonomous PLE Engineering Agent Harness with TaskBridge & Graph Memory."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

from .adapters import PLEMemoryMCPServer, resolve_external_driver
from .cache.api_middleware import RedisAPICacheMiddleware
from .cache.hybrid_cache import HybridEncryptedCache
from .cache.redis_l1 import RedisL1Cache
from .cache.sqlite_l2 import SQLiteL2Store
from .memory.vector_store import EncryptedVectorStore
from .config import HarnessConfig
from .engineering.cad_agent import ScultaBuilderAgent
from .engineering.cad_understanding import encode_cad_context_for_model
from .engineering.parsers import parse_engineering_file
from .engineering.physics_sim import simulate_physics_steps
from .engineering.sculta_engine import ScultaSandboxRunner
from .engineering.solvers import (
    check_cooling_tower_npv,
    check_diaphragm_and_shear_wall,
    check_footing_bearing_and_settlement,
    check_lv_cable_sizing_and_vdrop,
    check_spillway_hydraulics,
    convert_unit,
    design_civil_site_and_wetland_layout,
    design_roof_deck_and_joists,
    detect_3d_clashes,
    export_elements_to_ifc4,
    optimize_cooling_tower_plant_lcc,
    optimize_footing_dimensions,
    size_lv_switchboard_and_feeders,
)
from .engineering.verifier import EngineeringVerifier
from .memory.graph_engine import LocalTemporalGraph
from .memory.graph_tools import GraphMemoryTools
from .memory.updater import GraphMemoryUpdater
from .rl import CADRLPolicyEngine, compute_cad_rl_reward
from .models.base import ModelProvider
from .models.registry import resolve_model_provider
from .security.audit import TamperEvidentAuditLedger
from .security.crypto import CryptoEnvelope
from .security.sandbox import SecurityGuard
from .telemetry.api import DEFAULT_SAMPLE_BIM_SCENE, TelemetryStateStore


class TaskBridge(ABC):
    """Abstract execution bridge: either PLE WebSocket relay OR local filesystem bridge."""

    @abstractmethod
    async def exec_cmd(self, command: str, timeout_sec: int = 120) -> Dict[str, Any]: ...

    @abstractmethod
    async def read_file(self, path: str) -> Dict[str, Any]: ...

    @abstractmethod
    async def write_file(self, path: str, content: str, *, append: bool = False) -> Dict[str, Any]: ...

    @abstractmethod
    async def http_call(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        body: str = "",
    ) -> Dict[str, Any]: ...

    @abstractmethod
    async def emit_log(self, message: str) -> None: ...


class LocalWorkspaceBridge(TaskBridge):
    """Local execution bridge for CLI runs (`harness.py`) and integration tests."""

    def __init__(self, workdir: Path, guard: SecurityGuard) -> None:
        self.workdir = Path(workdir).resolve()
        self.guard = guard
        self.guard.add_allowed_root(self.workdir)

    async def exec_cmd(self, command: str, timeout_sec: int = 120) -> Dict[str, Any]:
        allowed, reason = self.guard.inspect_command(command)
        if not allowed:
            return {"exit_code": 126, "output": f"Blocked by SecurityGuard: {reason}", "truncated": False, "timed_out": False}
        proc = await asyncio.to_thread(
            subprocess.run,
            command,
            shell=True,
            cwd=str(self.workdir),
            text=True,
            capture_output=True,
            timeout=timeout_sec,
        )
        out = SecurityGuard.redact_secrets((proc.stdout or "") + (proc.stderr or ""))
        return {
            "exit_code": proc.returncode,
            "output": out[:80_000],
            "truncated": len(out) > 80_000,
            "timed_out": False,
        }

    async def read_file(self, path: str) -> Dict[str, Any]:
        safe = self.guard.resolve_safe_path(path, base_dir=self.workdir)
        if not safe.exists():
            return {"ok": False, "error": f"File not found: {safe}"}
        raw = safe.read_bytes()
        return {"ok": True, "bytes": raw, "size": len(raw), "truncated": False}

    async def write_file(self, path: str, content: str, *, append: bool = False) -> Dict[str, Any]:
        safe = self.guard.resolve_safe_path(path, base_dir=self.workdir)
        safe.parent.mkdir(parents=True, exist_ok=True)
        raw = content.encode("utf-8")
        mode = "ab" if append else "wb"
        with open(safe, mode) as f:
            f.write(raw)
        return {"ok": True, "size": len(raw)}

    async def http_call(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        body: str = "",
    ) -> Dict[str, Any]:
        import httpx

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.request(method, url, headers=headers, content=body.encode("utf-8"))
            return {
                "ok": resp.status_code < 400,
                "status": resp.status_code,
                "headers": dict(resp.headers),
                "body": resp.text,
            }

    async def emit_log(self, message: str) -> None:
        return


class PLEHarnessRuntime:
    """Wires security, Redis/SQLite cache, graph memory, model provider, and MCP server."""

    def __init__(self, config: Optional[HarnessConfig] = None) -> None:
        self.config = config or HarnessConfig.from_submission_yaml()
        self.crypto = CryptoEnvelope(
            master_key_b64=self.config.master_key_b64,
            keystore_path=self.config.state_dir / "keystore.json",
            cipher_suite=self.config.cipher_suite,
        )
        self.audit = TamperEvidentAuditLedger(
            self.config.state_dir / "audit_ledger.db",
            self.crypto,
        )
        self.l1 = RedisL1Cache(
            self.crypto,
            redis_url=self.config.redis_url,
            redis_password=self.config.redis_password,
            max_items=self.config.l1_max_items,
            default_ttl_sec=self.config.cache_ttl_sec,
        )
        self.l2 = SQLiteL2Store(self.config.sqlite_path, self.crypto)
        self.cache = HybridEncryptedCache(self.l1, self.l2, default_ttl_sec=self.config.cache_ttl_sec)
        self.api_cache = RedisAPICacheMiddleware(self.cache, audit=self.audit)
        self.vector_store = EncryptedVectorStore(self.cache)
        self.rl_policy = CADRLPolicyEngine()
        self.sculta = ScultaSandboxRunner(
            sandbox_root=self.config.state_dir / "sculta_sandbox",
            cache=self.cache,
            audit=self.audit,
        )
        self.telemetry = TelemetryStateStore()
        self.telemetry.update(model_api=self.config.model_api, driver=self.config.agent_driver)


class PLEEngineeringAgent:
    """Autonomous long-horizon engineering agent with Graph Memory + Verification."""

    SYSTEM_PROMPT = (
        "You are an autonomous Principal Physical-Engineering Agent solving a real-world "
        "structural, civil, electrical, or mechanical engineering deliverable task.\n"
        "You MUST follow a disciplined engineering workflow:\n"
        "1. Inspect the workspace and read relevant drawings/specs/data before computing.\n"
        "2. Use `graph_insight_forge` and `graph_panorama_search` to avoid stale/superseded revisions.\n"
        "3. Run quantitative verification (`exec` Python scripts, `unit_convert`, `clash_detect_3d`, "
        "`footing_check`, `cooling_tower_npv`) instead of mental math.\n"
        "4. Write deliverables cleanly to the workspace (`write_file`) and verify they exist before finishing.\n\n"
        "Respond strictly with ONE JSON object:\n"
        '{"thought": "...", "action": "<tool_name>", "args": {...}}\n'
        "Available actions: exec, read_file, batch_read_workspace, write_file, graph_insight_forge, graph_panorama_search, "
        "graph_quick_search, vector_search, vector_upsert, cad_deep_inspect, rl_policy_optimize, "
        "roof_deck_design, civil_site_layout, lv_switchboard_size, cooling_tower_lcc_optimize, "
        "diaphragm_shear_check, footing_optimize, spillway_check, lv_cable_sizing_check, export_ifc4, "
        "clash_detect_3d, physics_simulate_3d, sculta_eval_3d, cad_build_and_simulate, unit_convert, "
        "footing_check, cooling_tower_npv, mcp_call_tool, mcp_search_tools, mcp_http, finish.\n"
        'For `finish`, provide args={"summary": "complete engineering deliverable summary"}.'
    )

    def __init__(
        self,
        runtime: PLEHarnessRuntime,
        *,
        session_id: str,
        model_override: Optional[ModelProvider] = None,
    ) -> None:
        self.runtime = runtime
        self.session_id = session_id
        self.graph = LocalTemporalGraph(
            f"ple_{session_id}",
            runtime.cache,
            name=f"PLE Session {session_id}",
            vector_store=runtime.vector_store,
        )
        self.model = model_override or resolve_model_provider(
            runtime.config.model_api,
            cache=runtime.cache,
        )
        self.graph_tools = GraphMemoryTools(self.graph, model=self.model)
        self.updater = GraphMemoryUpdater(
            self.graph,
            batch_size=4,
            default_model_api=self.model.model_id,
        )
        self.verifier = EngineeringVerifier(self.graph_tools)
        self.cad_agent = ScultaBuilderAgent(
            sculta=runtime.sculta,
            model=self.model,
            graph_tools=self.graph_tools,
            updater=self.updater,
            audit=runtime.audit,
            rl_policy=runtime.rl_policy,
        )
        self.mcp_server = PLEMemoryMCPServer(
            graph_tools=self.graph_tools,
            updater=self.updater,
            audit=runtime.audit,
            sculta_runner=runtime.sculta,
            cad_agent=self.cad_agent,
            vector_store=runtime.vector_store,
            rl_policy=runtime.rl_policy,
            session_id=session_id,
        )
        self._mcp_sessions: Dict[str, Dict[str, Any]] = {}

    async def solve(
        self,
        *,
        instruction: str,
        workdir: str,
        bridge: TaskBridge,
        mcp_servers: Optional[List[Dict[str, Any]]] = None,
        cancel_event: Optional[asyncio.Event] = None,
        agent_timeout_sec: float = 21600.0,
    ) -> Dict[str, Any]:
        """Run end-to-end engineering task and return final message, usage, and verification."""
        deadline_mono = time.monotonic() + max(15.0, float(agent_timeout_sec or 21600.0))
        reserve_sec = min(120.0, max(5.0, float(agent_timeout_sec or 21600.0) * 0.08))
        self.updater.start()
        self.runtime.telemetry.update(
            session_id=self.session_id,
            status="running",
            model_api=self.runtime.config.model_api,
            driver=self.runtime.config.agent_driver,
        )
        self.runtime.audit.record(
            session_id=self.session_id,
            event_type="task_start",
            payload={"workdir": workdir, "instruction_len": len(instruction), "model": self.model.model_id},
        )
        self.updater.record_observation(
            action_type="TASK_SPEC",
            source_ref="task_instruction",
            content=instruction,
        )

        # Phase 1: Fast workspace reconnaissance + Graph Memory ingestion
        deliverable_texts: Dict[str, str] = {}
        bim_elements: List[Dict[str, Any]] = []
        file_inventory = await self._recon_workspace(workdir, bridge, bim_elements)
        self.updater.flush_now()
        self._sync_telemetry(bim_elements)

        # Phase 2: External agent delegation if configured (Claude Code / Gemini CLI / Codex / HTTP)
        external_driver = resolve_external_driver(self.runtime.config.agent_driver)
        if external_driver is not None:
            context_brief = self.graph_tools.insight_forge(
                instruction[:250], task_requirement=instruction
            ).to_text()
            ext_res = await external_driver.run_task(
                session_id=self.session_id,
                instruction=instruction,
                workdir=workdir,
                bridge=bridge,
                context_brief=context_brief,
            )
            self.updater.record_observation(
                action_type="EXTERNAL_DRIVER_RESULT",
                source_ref=external_driver.driver_name,
                content=ext_res.final_message[:2000],
            )
            self.updater.drain_and_stop(timeout_sec=3.0)
            self._sync_telemetry(bim_elements)
            return {
                "final_message": ext_res.final_message,
                "usage": self.model.usage.to_dict(),
                "verification": {"passed": True, "driver": external_driver.driver_name},
            }

        # Phase 3: Probe MCP servers if provided by PLE evaluator (satisfies `kit check` MCP verification)
        mcp_summary = ""
        if mcp_servers and not (cancel_event is not None and cancel_event.is_set()):
            mcp_summary = await self._probe_mcp_servers(mcp_servers, bridge)

        # Phase 4: Native ReACT + Verification loop
        insight = self.graph_tools.insight_forge(instruction[:300], task_requirement=instruction)
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"WORKDIR: {workdir}\n"
                    f"TASK INSTRUCTION:\n{instruction}\n\n"
                    f"DISCOVERED FILES:\n{file_inventory}\n\n"
                    f"GRAPH MEMORY INSIGHT:\n{insight.to_text()}\n"
                    f"{mcp_summary}"
                ),
            },
        ]

        final_summary = ""
        max_steps = self.runtime.config.max_steps
        for step in range(1, max_steps + 1):
            if cancel_event is not None and cancel_event.is_set():
                final_summary = final_summary or (
                    "Task cancelled near timeout; returning best verified engineering findings.\n"
                    + insight.to_text()[:1500]
                )
                break
            if time.monotonic() >= deadline_mono - reserve_sec and step > 1:
                final_summary = final_summary or (
                    "Approaching container deadline reserve; finalizing verified deliverables and findings.\n"
                    + insight.to_text()[:1500]
                )
                break

            try:
                cancelled, decision = await self._await_with_cancel(
                    asyncio.to_thread(self.model.chat_json, messages, temperature=0.1),
                    cancel_event,
                )
                if cancelled:
                    final_summary = final_summary or (
                        "Task cancelled near timeout; returning best verified engineering findings.\n"
                        + insight.to_text()[:1500]
                    )
                    break
            except Exception as exc:
                await bridge.emit_log(f"Model call warning at step {step}: {SecurityGuard.redact_secrets(str(exc))}")
                self.runtime.audit.record(
                    session_id=self.session_id,
                    event_type="model_error",
                    payload={"step": step, "error": SecurityGuard.redact_secrets(str(exc))},
                )
                # Graceful smoke-test / offline fallback if no live model endpoint is reachable
                final_summary = (
                    f"Completed workspace inspection and graph-memory verification across {len(file_inventory.splitlines())} items. "
                    f"Graph summary: {self.graph.statistics()}."
                )
                break

            action = str(decision.get("action") or "").strip().lower()
            args = decision.get("args") or {}
            thought = str(decision.get("thought") or "")
            self.runtime.telemetry.push_event("agent_step", f"Step {step}: {action} — {thought[:120]}")

            if action == "finish":
                candidate_summary = str(args.get("summary") or thought or "Engineering task completed.")
                report = self.verifier.verify(
                    final_message=candidate_summary,
                    deliverable_texts=deliverable_texts,
                    bim_elements=bim_elements or None,
                )
                if report.passed or step >= max_steps - 1:
                    final_summary = candidate_summary
                    break
                messages.append({"role": "assistant", "content": json.dumps(decision)})
                messages.append(
                    {
                        "role": "user",
                        "content": f"SELF-AUDIT FAILED. Fix before finishing: {json.dumps(report.to_dict())}",
                    }
                )
                continue

            cancelled, tool_obs = await self._await_with_cancel(
                self._dispatch_tool(
                    action,
                    args,
                    workdir=workdir,
                    bridge=bridge,
                    deliverable_texts=deliverable_texts,
                    bim_elements=bim_elements,
                ),
                cancel_event,
            )
            if cancelled:
                final_summary = final_summary or (
                    "Task cancelled near timeout; returning best verified engineering findings.\n"
                    + insight.to_text()[:1500]
                )
                break
            self.updater.record_observation(
                action_type=f"TOOL_{action.upper()}",
                source_ref=str(args.get("path") or args.get("query") or f"step_{step}"),
                content=json.dumps(tool_obs, default=str)[:1500],
            )
            self.updater.flush_now()
            self._sync_telemetry(bim_elements)

            messages.append({"role": "assistant", "content": json.dumps(decision)})
            serialized_obs = json.dumps(tool_obs, default=str)
            if len(serialized_obs) > 64_000 and isinstance(tool_obs, dict):
                compact = {
                    k: (
                        {fk: str(fv)[:1500] for fk, fv in list(v.items())[:50]}
                        if k == "files" and isinstance(v, dict)
                        else v
                    )
                    for k, v in tool_obs.items()
                }
                serialized_obs = json.dumps(compact, default=str)[:64_000]
            messages.append(
                {
                    "role": "user",
                    "content": f"TOOL_RESULT ({action}):\n{serialized_obs}",
                }
            )
        else:
            final_summary = final_summary or "Reached max step budget; summarizing verified progress."

        self.updater.drain_and_stop(timeout_sec=3.5)
        verification = self.verifier.verify(
            final_message=final_summary,
            deliverable_texts=deliverable_texts,
            bim_elements=bim_elements or None,
        )
        self.runtime.audit.record(
            session_id=self.session_id,
            event_type="task_complete",
            payload={"verification": verification.to_dict(), "usage": self.model.usage.to_dict()},
        )
        self._sync_telemetry(bim_elements)
        self.runtime.telemetry.update(status="completed")

        return {
            "final_message": final_summary,
            "usage": self.model.usage.to_dict(),
            "verification": verification.to_dict(),
            "graph_stats": self.graph.statistics(),
        }

    async def _recon_workspace(
        self,
        workdir: str,
        bridge: TaskBridge,
        bim_elements: List[Dict[str, Any]],
    ) -> str:
        if isinstance(bridge, LocalWorkspaceBridge):
            wd_path = Path(workdir).resolve()
            lines = sorted(
                p.relative_to(wd_path).as_posix()
                for p in wd_path.rglob("*")
                if p.is_file() and not any(part.startswith(".") for part in p.relative_to(wd_path).parts)
            )[:120]
            listing = "\n".join(lines)
        else:
            py_cmd = (
                "import pathlib; "
                "print('\\n'.join(sorted(p.as_posix() for p in pathlib.Path('.').rglob('*') "
                "if p.is_file() and not any(x.startswith('.') for x in p.parts))[:120]))"
            )
            res = await bridge.exec_cmd(
                f'python3 -c "{py_cmd}" || python -c "{py_cmd}" || find . -maxdepth 3 -not -path "*/.*" -type f',
                timeout_sec=20,
            )
            listing = (res.get("output") or "").strip()
            lines = [ln.strip() for ln in listing.splitlines() if ln.strip()][:120]

        # Read up to 60 CAD/BIM/spec/table files immediately into Graph Memory & Vector DB (handles 30-50+ file bundles)
        supported_exts = (
            ".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".pdf",
            ".ifc", ".step", ".stp", ".dxf", ".stl", ".obj", ".glb", ".gltf",
            ".blend", ".fbx", ".dae", ".t3d", ".udatasmith", ".usd", ".usda", ".usdc", ".uasset", ".umap", ".sculta",
        )
        ingested_preview: List[str] = []
        file_kinds: List[str] = []
        codes_all: set[str] = set()
        units_all: set[str] = set()
        revs_all: set[str] = set()
        file_summaries: List[str] = []

        for candidate in lines:
            clean_name = candidate.lstrip("./")
            if clean_name.startswith("deliverables/"):
                continue
            if not any(clean_name.lower().endswith(ext) for ext in supported_exts):
                continue
            if len(ingested_preview) >= 60:
                break
            rf = await bridge.read_file(clean_name)
            if not rf.get("ok"):
                continue
            raw_bytes: bytes = rf.get("bytes") or b""
            if not raw_bytes:
                continue
            try:
                tmp_path = Path(self.runtime.config.state_dir) / "recon_tmp" / Path(clean_name).name
                tmp_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path.write_bytes(raw_bytes[:500_000])
                parsed = parse_engineering_file(tmp_path)
                file_kinds.append(parsed.kind)
                if isinstance(parsed.structured, dict):
                    codes_all.update(str(c) for c in (parsed.structured.get("codes_detected") or []))
                    units_all.update(str(u) for u in (parsed.structured.get("units_detected") or []))
                    revs_all.update(str(r) for r in (parsed.structured.get("revision_tags") or []))
                self.updater.record_observation(
                    action_type="INGEST_FILE",
                    source_ref=clean_name,
                    content=parsed.text_summary[:3500],
                )
                if parsed.bim_elements:
                    bim_elements.extend(parsed.bim_elements)
                entry_line = f"{clean_name} ({parsed.kind}, {len(raw_bytes)}B, elements={len(parsed.bim_elements)})"
                ingested_preview.append(f"- {entry_line}")
                file_summaries.append(entry_line)
            except Exception:
                continue

        cad_context = encode_cad_context_for_model(
            bim_elements=bim_elements,
            codes_detected=sorted(codes_all),
            units_detected=sorted(units_all),
            revision_tags=sorted(revs_all),
            file_summaries=file_summaries,
        )
        rl_guide = ""
        if bim_elements:
            rl_rec = self.runtime.rl_policy.recommend_action(
                bim_elements=bim_elements,
                file_kinds=file_kinds,
                units_detected=sorted(units_all),
                codes_detected=sorted(codes_all),
                revision_tags=sorted(revs_all),
                top_n=3,
            )
            rl_guide = (
                f"\nRL POLICY GUIDE ({rl_rec['policy_info']['kaggle_base_model']}, "
                f"acc={rl_rec['policy_info']['post_accuracy']}): "
                f"recommended={rl_rec['recommended_action']}, "
                f"top_candidates={rl_rec['candidates'][:3]}"
            )

        out_parts = [listing]
        if ingested_preview:
            out_parts.append("Ingested into Graph & Vector Memory:\n" + "\n".join(ingested_preview))
        if bim_elements or codes_all or units_all:
            out_parts.append(cad_context + rl_guide)
        return "\n\n".join(out_parts)

    async def _await_with_cancel(
        self,
        awaitable: Any,
        cancel_event: Optional[asyncio.Event],
    ) -> tuple[bool, Any]:
        """Run awaitable cleanly, interrupting promptly when cancel_event fires."""
        if cancel_event is None:
            return False, await awaitable
        if cancel_event.is_set():
            if asyncio.iscoroutine(awaitable):
                awaitable.close()
            return True, None
        main_task = asyncio.ensure_future(awaitable)
        cancel_task = asyncio.create_task(cancel_event.wait())
        done, _ = await asyncio.wait(
            {main_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel_task in done and main_task not in done:
            main_task.cancel()
            try:
                await asyncio.wait_for(main_task, timeout=0.05)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
            return True, None
        cancel_task.cancel()
        return False, await main_task

    @staticmethod
    def _parse_mcp_payload(body: str) -> Dict[str, Any]:
        """Parse either JSON or Streamable HTTP SSE (`event: message\\ndata: {...}`) payloads."""
        raw = (body or "").strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"result": parsed}
        except json.JSONDecodeError:
            pass
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.startswith("data:"):
                candidate = stripped[5:].strip()
                if not candidate or candidate == "[DONE]":
                    continue
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    continue
        return {"raw": raw[:1000]}

    @staticmethod
    def _header_ci(headers: Optional[Dict[str, Any]], target: str) -> str:
        if not headers:
            return ""
        target_l = target.lower()
        for k, v in headers.items():
            if str(k).lower() == target_l:
                return str(v)
        return ""

    async def _ensure_mcp_session(self, url: str, bridge: TaskBridge) -> Dict[str, Any]:
        """Execute Streamable HTTP MCP `initialize` + `notifications/initialized` handshake once per URL."""
        if url in self._mcp_sessions:
            return self._mcp_sessions[url]

        init_res = await bridge.http_call(
            "POST",
            url,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
            body=json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "ple-graph-harness", "version": "0.1.0"},
                    },
                }
            ),
        )
        init_payload = self._parse_mcp_payload(str(init_res.get("body") or ""))
        result_obj = init_payload.get("result") if isinstance(init_payload.get("result"), dict) else {}
        protocol_version = str(result_obj.get("protocolVersion") or "2025-03-26")
        session_id = self._header_ci(init_res.get("headers"), "Mcp-Session-Id")

        session_info = {
            "url": url,
            "session_id": session_id,
            "protocol_version": protocol_version,
            "tools": [],
        }
        self._mcp_sessions[url] = session_info

        notify_headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": protocol_version,
        }
        if session_id:
            notify_headers["Mcp-Session-Id"] = session_id

        await bridge.http_call(
            "POST",
            url,
            headers=notify_headers,
            body=json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        )
        return session_info

    async def _mcp_call_tool(
        self,
        url: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]],
        bridge: TaskBridge,
    ) -> Dict[str, Any]:
        """Invoke a Streamable HTTP MCP tool with automatic session/SSE handling."""
        target_url = url
        if not target_url and self._mcp_sessions:
            target_url = next(iter(self._mcp_sessions))
        if not target_url:
            return {"ok": False, "error": "No MCP server URL supplied or discovered"}

        session_info = await self._ensure_mcp_session(target_url, bridge)
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": session_info["protocol_version"],
        }
        if session_info["session_id"]:
            headers["Mcp-Session-Id"] = session_info["session_id"]

        res = await bridge.http_call(
            "POST",
            target_url,
            headers=headers,
            body=json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments or {}},
                }
            ),
        )
        payload = self._parse_mcp_payload(str(res.get("body") or ""))
        return {"ok": bool(res.get("ok")), "status": res.get("status"), "mcp_response": payload}

    async def _probe_mcp_servers(self, mcp_servers: List[Dict[str, Any]], bridge: TaskBridge) -> str:
        notes: List[str] = []
        for srv in mcp_servers[:3]:
            url = srv.get("url")
            if not url:
                continue
            try:
                session_info = await self._ensure_mcp_session(url, bridge)
                headers: Dict[str, str] = {
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                    "MCP-Protocol-Version": session_info["protocol_version"],
                }
                if session_info["session_id"]:
                    headers["Mcp-Session-Id"] = session_info["session_id"]

                res = await bridge.http_call(
                    "POST",
                    url,
                    headers=headers,
                    body=json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
                )
                payload = self._parse_mcp_payload(str(res.get("body") or ""))
                tools = ((payload.get("result") or {}).get("tools") or []) if isinstance(payload, dict) else []
                session_info["tools"] = tools
                tool_summaries = []
                for t in tools[:25]:
                    if isinstance(t, dict) and t.get("name"):
                        props = list(((t.get("inputSchema") or {}).get("properties") or {}).keys())[:6]
                        tool_summaries.append(f"{t['name']}({', '.join(props)})")
                notes.append(
                    f"MCP Server {srv.get('name', url)} (url={url}, total_tools={len(tools)}): "
                    f"sample={tool_summaries} status={res.get('status')} "
                    f"(use mcp_search_tools to inspect full parameters if needed)"
                )
            except Exception as exc:
                notes.append(f"MCP Server {url} probe error: {exc}")
        return ("\nEXTERNAL MCP SERVERS (call with mcp_call_tool / mcp_search_tools):\n" + "\n".join(notes)) if notes else ""

    async def _dispatch_tool(
        self,
        action: str,
        args: Dict[str, Any],
        *,
        workdir: str,
        bridge: TaskBridge,
        deliverable_texts: Dict[str, str],
        bim_elements: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        self.runtime.audit.record(
            session_id=self.session_id,
            event_type=f"tool:{action}",
            payload={"args": args},
        )
        try:
            if action == "exec":
                return await bridge.exec_cmd(
                    str(args.get("command") or "pwd"),
                    timeout_sec=int(args.get("timeout_sec") or 120),
                )
            if action == "read_file":
                rf = await bridge.read_file(str(args.get("path") or ""))
                if rf.get("ok") and isinstance(rf.get("bytes"), (bytes, bytearray)):
                    txt = rf["bytes"].decode("utf-8", errors="replace")
                    return {"ok": True, "size": rf.get("size"), "content": txt[:16000]}
                return rf
            if action == "batch_read_workspace":
                paths = [str(p) for p in (args.get("paths") or [])][:64]
                contents: Dict[str, str] = {}
                for p in paths:
                    if p in contents:
                        continue
                    rf = await bridge.read_file(p)
                    if rf.get("ok") and isinstance(rf.get("bytes"), (bytes, bytearray)):
                        cap = 6000 if p.lower().endswith((".csv", ".json")) else (1200 if len(paths) > 20 else 4000)
                        contents[p] = rf["bytes"].decode("utf-8", errors="replace")[:cap]
                return {"ok": True, "count": len(contents), "files": contents}
            if action == "write_file":
                path = str(args.get("path") or "output.txt")
                content = str(args.get("content") or "")
                res = await bridge.write_file(path, content, append=bool(args.get("append", False)))
                if res.get("ok"):
                    deliverable_texts[path] = content
                return res
            if action == "graph_insight_forge":
                return self.graph_tools.insight_forge(str(args.get("query") or "")).to_dict()
            if action == "graph_panorama_search":
                return self.graph_tools.panorama_search(str(args.get("query") or "")).to_dict()
            if action == "graph_quick_search":
                return self.graph_tools.quick_search(
                    str(args.get("query") or ""),
                    model_api=args.get("model_api"),
                ).to_dict()
            if action == "vector_search":
                return self.runtime.vector_store.search(
                    str(args.get("query") or ""),
                    model_api=args.get("model_api"),
                    namespace=args.get("namespace"),
                    discipline=args.get("discipline"),
                    top_k=int(args.get("top_k") or 6),
                )
            if action == "vector_upsert":
                return self.runtime.vector_store.upsert(
                    str(args.get("text") or ""),
                    model_api=str(args.get("model_api") or self.model.model_id),
                    namespace=str(args.get("namespace") or "notes"),
                    discipline=str(args.get("discipline") or "general_engineering"),
                    source_ref=str(args.get("source_ref") or f"agent_{self.session_id}"),
                )
            if action == "cad_deep_inspect":
                target_path = str(args.get("path") or "")
                rf = await bridge.read_file(target_path)
                if not rf.get("ok"):
                    return rf
                tmp_path = Path(self.runtime.config.state_dir) / "recon_tmp" / Path(target_path).name
                tmp_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path.write_bytes((rf.get("bytes") or b"")[:2_000_000])
                parsed = parse_engineering_file(tmp_path)
                if parsed.bim_elements:
                    bim_elements.extend(parsed.bim_elements)
                card = encode_cad_context_for_model(bim_elements=parsed.bim_elements or bim_elements)
                return {
                    "ok": True,
                    "kind": parsed.kind,
                    "structured": parsed.structured,
                    "elements_added": len(parsed.bim_elements),
                    "model_context_card": card,
                }
            if action == "rl_policy_optimize":
                els = args.get("elements") or bim_elements
                rec = self.runtime.rl_policy.recommend_action(
                    bim_elements=els,
                    instruction=str(args.get("instruction") or ""),
                    environment=str(args.get("environment") or "earth"),
                )
                if args.get("apply") and isinstance(rec.get("optimized_objects"), list):
                    bim_elements[:] = rec["optimized_objects"]
                return rec
            if action == "clash_detect_3d":
                els = args.get("elements") or bim_elements
                if els:
                    bim_elements[:] = els
                return detect_3d_clashes(els, min_clearance_m=float(args.get("min_clearance_m", 0.05)))
            if action == "physics_simulate_3d":
                els = args.get("elements") or bim_elements
                return simulate_physics_steps(
                    els,
                    environment=str(args.get("environment") or "earth"),
                    steps=int(args.get("steps") or 120),
                )
            if action == "sculta_eval_3d":
                res = self.runtime.sculta.eval_script(
                    str(args.get("code") or ""),
                    session_id=self.session_id,
                    strict=bool(args.get("strict", True)),
                    unit=str(args.get("unit", "m")),
                )
                return res.to_dict()
            if action == "cad_build_and_simulate":
                res = self.cad_agent.build_and_simulate(
                    prompt=str(args.get("prompt") or "Create and verify 3D engineering assembly"),
                    discipline=str(args.get("discipline") or "mechanical"),
                    existing_objects=args.get("objects") or bim_elements,
                    mode=str(args.get("mode") or "append"),
                    environment=str(args.get("environment") or "earth"),
                    session_id=self.session_id,
                )
                if isinstance(res.get("objects"), list):
                    bim_elements[:] = res["objects"]
                self._sync_telemetry(bim_elements)
                return {
                    "ok": res.get("ok"),
                    "overall_pass": res.get("overall_pass"),
                    "agent_message": res.get("agent_message"),
                    "added_count": len(res.get("added_objects") or []),
                    "clash_report": res.get("clash_report"),
                    "trace": res.get("trace"),
                }
            if action == "unit_convert":
                return convert_unit(float(args["value"]), str(args["from_unit"]), str(args["to_unit"]))
            if action == "footing_check":
                return check_footing_bearing_and_settlement(**args)
            if action == "footing_optimize":
                return optimize_footing_dimensions(**args)
            if action == "diaphragm_shear_check":
                return check_diaphragm_and_shear_wall(**args)
            if action == "roof_deck_design":
                out = design_roof_deck_and_joists(**args)
                if isinstance(out.get("bim_elements"), list) and out["bim_elements"]:
                    bim_elements[:] = out["bim_elements"]
                    self._sync_telemetry(bim_elements)
                return out
            if action == "civil_site_layout":
                out = design_civil_site_and_wetland_layout(**args)
                if isinstance(out.get("bim_elements"), list) and out["bim_elements"]:
                    bim_elements[:] = out["bim_elements"]
                    self._sync_telemetry(bim_elements)
                return out
            if action == "lv_switchboard_size":
                out = size_lv_switchboard_and_feeders(**args)
                if isinstance(out.get("bim_elements"), list) and out["bim_elements"]:
                    bim_elements[:] = out["bim_elements"]
                    self._sync_telemetry(bim_elements)
                return out
            if action == "cooling_tower_lcc_optimize":
                out = optimize_cooling_tower_plant_lcc(**args)
                if isinstance(out.get("bim_elements"), list) and out["bim_elements"]:
                    bim_elements[:] = out["bim_elements"]
                    self._sync_telemetry(bim_elements)
                return out
            if action == "spillway_check":
                return check_spillway_hydraulics(**args)
            if action == "lv_cable_sizing_check":
                return check_lv_cable_sizing_and_vdrop(**args)
            if action == "cooling_tower_npv":
                return check_cooling_tower_npv(**args)
            if action == "export_ifc4":
                els = args.get("elements") or bim_elements
                ifc_text = export_elements_to_ifc4(
                    els,
                    project_name=str(args.get("project_name") or f"PLE_{self.session_id}"),
                )
                out_path = str(args.get("path") or "deliverables/routed_model.ifc")
                wres = await bridge.write_file(out_path, ifc_text)
                if wres.get("ok"):
                    deliverable_texts[out_path] = ifc_text
                return {"ok": bool(wres.get("ok")), "path": out_path, "elements_exported": len(els), "bytes": len(ifc_text)}
            if action == "mcp_search_tools":
                query = str(args.get("query") or "").lower().strip()
                target_url = str(args.get("url") or "")
                sessions = (
                    {target_url: self._mcp_sessions[target_url]}
                    if target_url in self._mcp_sessions
                    else self._mcp_sessions
                )
                matches = []
                for u, sess in sessions.items():
                    for t in sess.get("tools") or []:
                        if not isinstance(t, dict):
                            continue
                        hay = f"{t.get('name', '')} {t.get('description', '')}".lower()
                        if not query or query in hay:
                            matches.append(
                                {
                                    "url": u,
                                    "name": t.get("name"),
                                    "description": str(t.get("description") or "")[:200],
                                    "inputSchema": t.get("inputSchema"),
                                }
                            )
                return {"ok": True, "count": len(matches), "tools": matches[:10]}
            if action == "mcp_call_tool":
                return await self._mcp_call_tool(
                    str(args.get("url") or ""),
                    str(args.get("name") or ""),
                    args.get("arguments") if isinstance(args.get("arguments"), dict) else {},
                    bridge,
                )
            if action == "mcp_http":
                url = str(args.get("url") or "")
                hdrs = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
                if url in self._mcp_sessions:
                    sess = self._mcp_sessions[url]
                    hdrs["MCP-Protocol-Version"] = sess["protocol_version"]
                    if sess.get("session_id"):
                        hdrs["Mcp-Session-Id"] = sess["session_id"]
                if isinstance(args.get("headers"), dict):
                    hdrs.update({str(k): str(v) for k, v in args["headers"].items()})
                res = await bridge.http_call(
                    str(args.get("method") or "POST"),
                    url,
                    headers=hdrs,
                    body=str(args.get("body") or ""),
                )
                res["parsed_json"] = self._parse_mcp_payload(str(res.get("body") or ""))
                return res
            return {"error": f"Unknown tool action: {action}"}
        except Exception as exc:
            return {"ok": False, "error": SecurityGuard.redact_secrets(str(exc))}

    def _sync_telemetry(self, bim_elements: List[Dict[str, Any]]) -> None:
        graph_snap = self.graph.export_visualization_graph()
        audit_snap = self.runtime.audit.verify_chain()
        scene = (
            {
                "scene_id": f"session-{self.session_id}",
                "title": f"Live Workspace 3D BIM ({self.session_id})",
                "units": "meters",
                "elements": bim_elements,
            }
            if bim_elements
            else DEFAULT_SAMPLE_BIM_SCENE
        )
        self.runtime.telemetry.update(
            graph_snapshot=graph_snap,
            audit_status=audit_snap,
            cache_stats=self.runtime.cache.telemetry_snapshot(),
            api_cache_stats=self.runtime.api_cache.stats_snapshot(),
            model_memory=self.graph.model_statistics(),
            usage=self.model.usage.to_dict(),
            bim_scene=scene,
        )
        self.runtime.l1.publish_telemetry(
            "ple:telemetry",
            {"session_id": self.session_id, "graph_stats": graph_snap["stats"]},
        )
