import warnings
from pathlib import Path


class WhisperTranscriber:
    def __init__(self, model_name: str, device: str | None) -> None:
        import whisper

        try:
            self.model = whisper.load_model(model_name, device=device)
        except Exception as error:
            raise RuntimeError(f"Could not load Whisper model {model_name}: {error}") from error

        self.model_name = f"Whisper {model_name}"

    def transcribe(self, audio_path: Path) -> str:
        use_fp16 = str(self.model.device).startswith("cuda")
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="FP16 is not supported on CPU",
                category=UserWarning,
            )
            try:
                return self.model.transcribe(str(audio_path), fp16=use_fp16)["text"]
            except Exception as error:
                raise RuntimeError(f"Whisper failed: {error}") from error
