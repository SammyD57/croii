import tempfile
from pathlib import Path


MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
NEMO_MODELS = {
    "parakeet": "parakeet-tdt-0.6b-v3.nemo",
    "canary": "canary-1b-v2.nemo",
}


def nemo_hypothesis_text(output: object) -> str:
    if hasattr(output, "text"):
        return str(output.text)
    if isinstance(output, dict):
        return str(output.get("text", ""))
    return str(output)


class NemoTranscriber:
    def __init__(self, model_name: str, device: str | None, temp_dir: Path) -> None:
        if model_name not in NEMO_MODELS:
            available = ", ".join(NEMO_MODELS)
            raise ValueError(f"Unknown NeMo model {model_name!r}; choose from: {available}")

        import nemo.collections.asr as nemo_asr
        from nemo.utils import logging as nemo_logging

        model_path = MODELS_DIR / NEMO_MODELS[model_name]
        if not model_path.is_file():
            raise RuntimeError(f"NeMo model not found: {model_path}")

        temp_dir = temp_dir.resolve()
        temp_dir.mkdir(parents=True, exist_ok=True)
        previous_tempdir = tempfile.tempdir
        previous_verbosity = nemo_logging.get_verbosity()
        try:
            tempfile.tempdir = str(temp_dir)
            nemo_logging.set_verbosity(nemo_logging.ERROR)
            try:
                self.model = nemo_asr.models.ASRModel.restore_from(
                    str(model_path),
                    map_location=device or "cpu",
                )
            except Exception as error:
                raise RuntimeError(f"Could not load NeMo model {model_name}: {error}") from error
        finally:
            tempfile.tempdir = previous_tempdir
            nemo_logging.set_verbosity(previous_verbosity)

        self.model.eval()
        self.model_name = f"NeMo {model_name}"
        self.transcribe_options = {}
        if model_name == "canary":
            self.transcribe_options = {
                "task": "asr",
                "source_lang": "en",
                "target_lang": "en",
                "pnc": True,
            }

    def transcribe(self, audio_path: Path) -> str:
        try:
            outputs = self.model.transcribe(
                audio=[str(audio_path)],
                batch_size=1,
                num_workers=0,
                return_hypotheses=True,
                verbose=False,
                **self.transcribe_options,
            )
            return nemo_hypothesis_text(outputs[0])
        except Exception as error:
            raise RuntimeError(f"NeMo failed: {error}") from error
