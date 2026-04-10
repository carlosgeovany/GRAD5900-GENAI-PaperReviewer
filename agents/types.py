from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class AgentOutput:
    agent_name: str
    summary: str
    details: str
    metadata: Dict[str, object] = field(default_factory=dict)
