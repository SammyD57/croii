from pathlib import Path
from typing import Protocol


class Transcriber(Protocol):
    model_name: str

    def transcribe(self, audio_path: Path) -> str: ...
