from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ASRResult:
    text: str
    language: str
    latency_ms: int


class ASRAdapter(ABC):
    """Base interface for all ASR engines."""

    @abstractmethod
    def transcribe(self, audio_path: str, language: str | None = None) -> ASRResult:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    def config(self) -> dict:
        return {"engine": self.name}

    def reload(self, **kwargs) -> bool:
        """Hot-reload with new settings. Returns True if reloaded."""
        return False
