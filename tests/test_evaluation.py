import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import Mock, patch

from croii.adapters import DEFAULT_MODELS, create_transcriber
from croii.evaluation import AudioSample, evaluate, load_dataset, word_error_rate


class FakeTranscriber:
    model_name = "Fake ASR"

    def __init__(self, output: str) -> None:
        self.output = output
        self.transcribed: list[Path] = []

    def transcribe(self, audio_path: Path) -> str:
        self.transcribed.append(audio_path)
        return self.output


class EvaluationTests(unittest.TestCase):
    def test_word_error_rate_normalizes_case_and_punctuation(self) -> None:
        self.assertEqual(word_error_rate(["Hello, world!"], ["hello there"]), 0.5)

    def test_evaluate_uses_transcriber_and_keeps_references(self) -> None:
        audio_path = Path("clip.wav")
        transcriber = FakeTranscriber("hello world")
        samples = [AudioSample("clip", audio_path, "Hello, world!")]

        result = evaluate(transcriber, samples)

        self.assertEqual(result.model_name, "Fake ASR")
        self.assertEqual(result.references, ["Hello, world!"])
        self.assertEqual(result.hypotheses, ["hello world"])
        self.assertEqual(result.wer, 0)
        self.assertEqual(transcriber.transcribed, [audio_path])

    def test_load_dataset_returns_samples_and_honors_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory)
            wavs_dir = dataset_dir / "wavs"
            wavs_dir.mkdir()
            (wavs_dir / "clip.wav").touch()
            (dataset_dir / "metadata.csv").write_text(
                "clip|unused|Reference transcript\n",
                encoding="utf-8",
            )

            samples = load_dataset(dataset_dir, limit=1)

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].audio_id, "clip")
        self.assertEqual(samples[0].reference, "Reference transcript")

    def test_load_dataset_skips_missing_audio_and_warns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory)
            wavs_dir = dataset_dir / "wavs"
            wavs_dir.mkdir()
            (wavs_dir / "available.wav").touch()
            (dataset_dir / "metadata.csv").write_text(
                "missing|unused|Missing reference\n"
                "available|unused|Available reference\n",
                encoding="utf-8",
            )

            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                samples = load_dataset(dataset_dir, limit=1)

        self.assertEqual([sample.audio_id for sample in samples], ["available"])
        self.assertEqual(len(caught_warnings), 1)
        self.assertIn("Skipping 1 dataset entries with missing audio", str(caught_warnings[0].message))

    def test_load_dataset_fails_if_no_audio_files_are_available(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory)
            (dataset_dir / "wavs").mkdir()
            (dataset_dir / "metadata.csv").write_text(
                "missing|unused|Reference\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "No audio files found"):
                load_dataset(dataset_dir)

    def test_transformers_backend_defaults_to_wav2vec2(self) -> None:
        self.assertEqual(DEFAULT_MODELS["transformers"], "facebook/wav2vec2-base-960h")

    def test_transformers_transcriber_loads_pipeline_and_returns_text(self) -> None:
        audio_path = Path("clip.wav")
        pipeline_instance = Mock(return_value={"text": "recognized words"})
        pipeline_mock = Mock(return_value=pipeline_instance)

        with (
            patch("transformers.pipeline", pipeline_mock),
            patch("transformers.pipelines.pipeline", pipeline_mock),
        ):
            transcriber = create_transcriber(
                "transformers",
                DEFAULT_MODELS["transformers"],
                "cpu",
                Path("models"),
            )
            result = transcriber.transcribe(audio_path)

        self.assertEqual(result, "recognized words")
        self.assertEqual(transcriber.model_name, "Transformers facebook/wav2vec2-base-960h")
        pipeline_mock.assert_called_once()
        pipeline_instance.assert_called_once_with(str(audio_path))


if __name__ == "__main__":
    unittest.main()
