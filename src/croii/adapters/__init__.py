from pathlib import Path
from typing import Callable

from .base import Transcriber
from .lex import LexTranscriber
from .nemo import NemoTranscriber
from .qwen import QwenTranscriber
from .transformers import TransformersTranscriber
from .whisper import WhisperTranscriber


DEFAULT_MODELS = {
    "whisper": "base",
    "nemo": "parakeet",
    "transformers": "facebook/wav2vec2-base-960h",
    "qwen": "Qwen/Qwen3-ASR-1.7B",
    "lex": "AWS Lex V2",
}

BackendFactory = Callable[[str, str | None, Path], Transcriber]


def _create_whisper(model: str, device: str | None, _: Path) -> Transcriber:
    return WhisperTranscriber(model, device)


def _create_nemo(model: str, device: str | None, temp_dir: Path) -> Transcriber:
    return NemoTranscriber(model, device, temp_dir)


def _create_transformers(model: str, device: str | None, _: Path) -> Transcriber:
    return TransformersTranscriber(model, device)


def _create_qwen(model: str, device: str | None, _: Path) -> Transcriber:
    return QwenTranscriber(model, device)


def _create_lex(_: str, _device: str | None, _temp_dir: Path) -> Transcriber:
    del _device, _temp_dir
    return LexTranscriber()


BACKENDS: dict[str, BackendFactory] = {
    "whisper": _create_whisper,
    "nemo": _create_nemo,
    "transformers": _create_transformers,
    "qwen": _create_qwen,
    "lex": _create_lex,
}


def create_transcriber(
    backend: str,
    model: str,
    device: str | None,
    temp_dir: Path,
) -> Transcriber:
    try:
        factory = BACKENDS[backend]
    except KeyError as error:
        raise ValueError(f"Unknown ASR backend: {backend}") from error
    return factory(model, device, temp_dir)
