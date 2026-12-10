"""Universal AI Agent adapters (MCP JSON-RPC 2.0 + CLI/HTTP external agent drivers)."""

from .agent_driver import (
    AgentRunResult,
    HTTPEndpointAgentDriver,
    SubprocessAgentDriver,
    UniversalAgentDriver,
    resolve_external_driver,
)
from .mcp_bridge import PLEMemoryMCPServer

__all__ = [
    "AgentRunResult",
    "HTTPEndpointAgentDriver",
    "PLEMemoryMCPServer",
    "SubprocessAgentDriver",
    "UniversalAgentDriver",
    "resolve_external_driver",
]
