from pathlib import Path


class QwenTranscriber:
    def __init__(self, model_name: str, device: str | None) -> None:
        try:
            import torch
            from qwen_asr import Qwen3ASRModel
        except ImportError as error:
            raise RuntimeError(
                "The Qwen backend requires the 'qwen-asr' and 'torch' packages"
            ) from error

        if device is None:
            device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            requested_device = torch.device(device)
            device_map = str(requested_device)
            if requested_device.type == "cuda" and requested_device.index is None:
                device_map = "cuda:0"

        dtype = torch.float16 if device_map.startswith("cuda") else torch.float32
        try:
            self.model = Qwen3ASRModel.from_pretrained(
                model_name,
                dtype=dtype,
                device_map=device_map,
                max_inference_batch_size=1,
                max_new_tokens=256,
            )
        except Exception as error:
            raise RuntimeError(
                f"Could not load Qwen ASR model {model_name}: {error}"
            ) from error

        self.model_name = f"Qwen {model_name}"

    def transcribe(self, audio_path: Path) -> str:
        try:
            results = self.model.transcribe(audio=str(audio_path), language=None)
        except Exception as error:
            raise RuntimeError(f"Qwen ASR failed: {error}") from error
        if not results:
            raise RuntimeError("Qwen ASR returned no transcription results")

        result = results[0]
        text = result.get("text") if isinstance(result, dict) else getattr(result, "text", None)
        if not isinstance(text, str):
            raise RuntimeError(f"Unexpected Qwen ASR output: {result!r}")
        return text
