# shared: message/safety shapes + Orchestrator interface
from dataclasses import dataclass

#ideally safety message is sent to orchestrator. orchestrator can publish to robot and to event bus
@dataclass 
class SafetyMessage:
    pass 


@dataclass
class OrchestratorMessage:
    pass


@dataclass
class UserMessage:
    pass