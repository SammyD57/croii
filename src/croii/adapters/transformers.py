from pathlib import Path


class TransformersTranscriber:
    def __init__(self, model_name: str, device: str | None) -> None:
        try:
            import torch
            from transformers import pipeline
        except ImportError as error:
            raise RuntimeError(
                "The Transformers backend requires the 'transformers' and 'torch' packages"
            ) from error

        pipeline_options: dict[str, object] = {
            "task": "automatic-speech-recognition",
            "model": model_name,
        }
        if device is not None:
            pipeline_options["device"] = torch.device(device)

        try:
            self.pipeline = pipeline(**pipeline_options)
        except Exception as error:
            raise RuntimeError(
                f"Could not load Transformers ASR model {model_name}: {error}"
            ) from error

        self.model_name = f"Transformers {model_name}"

    def transcribe(self, audio_path: Path) -> str:
        try:
            result = self.pipeline(str(audio_path))
        except Exception as error:
            raise RuntimeError(f"Transformers failed: {error}") from error
        if not isinstance(result, dict) or not isinstance(result.get("text"), str):
            raise RuntimeError(f"Unexpected Transformers output: {result!r}")
        return result["text"]
