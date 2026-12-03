import base64
import csv
import gzip
import io
import math
import os
import struct
import sys
import tempfile
import types
import unittest
import warnings
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from croii.adapters import DEFAULT_MODELS, create_transcriber
from croii.cli import main
from croii.benchmarking import (
    CSV_FIELDS,
    add_white_noise,
    append_benchmark_csv,
    audio_duration_seconds,
    benchmark,
)
from croii.evaluation import AudioSample, evaluate, load_dataset, word_error_rate
from croii.rtf import estimate_rtf, main as rtf_main


class FakeTranscriber:
    model_name = "Fake ASR"

    def __init__(self, output: str) -> None:
        self.output = output
        self.transcribed: list[Path] = []

    def transcribe(self, audio_path: Path) -> str:
        self.transcribed.append(audio_path)
        return self.output


class FakeTorchDevice:
    def __init__(self, value: str) -> None:
        self.value = value
        self.type, _, index = value.partition(":")
        self.index = int(index) if index else None

    def __str__(self) -> str:
        return self.value


def fake_torch_module() -> types.ModuleType:
    module = types.ModuleType("torch")
    module.device = FakeTorchDevice
    module.float16 = object()
    module.float32 = object()
    module.cuda = types.SimpleNamespace(is_available=lambda: False)
    return module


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
        self.assertEqual(DEFAULT_MODELS["qwen"], "Qwen/Qwen3-ASR-1.7B")

    def test_transformers_transcriber_loads_pipeline_and_returns_text(self) -> None:
        audio_path = Path("clip.wav")
        pipeline_instance = Mock(return_value={"text": "recognized words"})
        pipeline_mock = Mock(return_value=pipeline_instance)
        transformers_module = types.ModuleType("transformers")
        transformers_module.pipeline = pipeline_mock
        torch_module = fake_torch_module()

        with (
            patch.dict(
                sys.modules,
                {"torch": torch_module, "transformers": transformers_module},
            ),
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
        self.assertEqual(
            pipeline_mock.call_args.kwargs["task"],
            "automatic-speech-recognition",
        )
        self.assertEqual(pipeline_mock.call_args.kwargs["model"], DEFAULT_MODELS["transformers"])
        self.assertEqual(pipeline_mock.call_args.kwargs["device"].type, "cpu")
        pipeline_instance.assert_called_once_with(str(audio_path))

    def test_qwen_transcriber_loads_model_and_returns_text(self) -> None:
        audio_path = Path("clip.wav")
        transcription = types.SimpleNamespace(text="recognized words")
        model = Mock()
        model.transcribe.return_value = [transcription]
        model_class = Mock()
        model_class.from_pretrained.return_value = model
        qwen_module = types.ModuleType("qwen_asr")
        qwen_module.Qwen3ASRModel = model_class
        torch_module = fake_torch_module()

        with patch.dict(sys.modules, {"qwen_asr": qwen_module, "torch": torch_module}):
            transcriber = create_transcriber(
                "qwen",
                DEFAULT_MODELS["qwen"],
                "cpu",
                Path("models"),
            )
            result = transcriber.transcribe(audio_path)

        self.assertEqual(result, "recognized words")
        self.assertEqual(transcriber.model_name, "Qwen Qwen/Qwen3-ASR-1.7B")
        model_class.from_pretrained.assert_called_once_with(
            DEFAULT_MODELS["qwen"],
            dtype=torch_module.float32,
            device_map="cpu",
            max_inference_batch_size=1,
            max_new_tokens=256,
        )
        model.transcribe.assert_called_once_with(audio=str(audio_path), language=None)

    def test_lex_transcriber_resamples_and_returns_decoded_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "clip.wav"
            with wave.open(str(audio_path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(22050)
                audio.writeframes(b"\xe8\x03" * 22050)

            lex_client = Mock(
                return_value={
                    "inputTranscript": base64.b64encode(
                        gzip.compress(b"recognized words")
                    ).decode("ascii")
                }
            )
            boto3_module = types.ModuleType("boto3")
            boto3_module.client = Mock(
                return_value=types.SimpleNamespace(recognize_utterance=lex_client)
            )
            environment = {
                "AWS_LEX_BOT_ID": "bot-id-1234",
                "AWS_LEX_BOT_ALIAS_ID": "alias-id",
                "AWS_LEX_LOCALE_ID": "en_US",
            }

            with (
                patch.dict(os.environ, environment),
                patch.dict(sys.modules, {"boto3": boto3_module}),
            ):
                transcriber = create_transcriber(
                    "lex",
                    DEFAULT_MODELS["lex"],
                    None,
                    Path("models"),
                )
                result = transcriber.transcribe(audio_path)

        self.assertEqual(result, "recognized words")
        self.assertEqual(transcriber.model_name, "AWS Lex V2 bot-id-1234/alias-id/en_US")
        boto3_module.client.assert_called_once_with("lexv2-runtime")
        call = lex_client.call_args.kwargs
        self.assertEqual(call["botId"], "bot-id-1234")
        self.assertEqual(call["botAliasId"], "alias-id")
        self.assertEqual(call["localeId"], "en_US")
        self.assertEqual(call["requestContentType"], "audio/l16; rate=16000; channels=1")
        self.assertEqual(call["responseContentType"], "text/plain; charset=utf-8")
        self.assertEqual(len(call["inputStream"]), 16000 * 2)
        self.assertGreaterEqual(len(call["sessionId"]), 2)

    def test_lex_transcriber_requires_bot_environment(self) -> None:
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("croii.adapters.lex.load_dotenv"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "AWS_LEX_BOT_ID, AWS_LEX_BOT_ALIAS_ID, AWS_LEX_LOCALE_ID",
            ):
                create_transcriber("lex", DEFAULT_MODELS["lex"], None, Path("models"))

    def test_lex_transcriber_loads_dotenv_and_respects_existing_environment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            Path(temporary_directory, ".env").write_text(
                "AWS_LEX_BOT_ID=file-bot\n"
                "AWS_LEX_BOT_ALIAS_ID=file-alias\n"
                "AWS_LEX_LOCALE_ID=en_US\n",
                encoding="utf-8",
            )
            boto3_module = types.ModuleType("boto3")
            boto3_module.client = Mock(return_value=Mock())
            with (
                patch.dict(os.environ, {"AWS_LEX_BOT_ID": "environment-bot"}, clear=True),
                patch.dict(sys.modules, {"boto3": boto3_module}),
                patch(
                    "croii.adapters.lex.Path.cwd",
                    return_value=Path(temporary_directory),
                ),
            ):
                transcriber = create_transcriber(
                    "lex",
                    DEFAULT_MODELS["lex"],
                    None,
                    Path("models"),
                )

        self.assertEqual(
            transcriber.model_name,
            "AWS Lex V2 environment-bot/file-alias/en_US",
        )

    def test_lex_transcriber_loads_dotenv_from_package_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            package_directory = temporary_path / "src" / "croii"
            package_directory.mkdir(parents=True)
            (package_directory / ".env").write_text(
                "AWS_LEX_BOT_ID=package-bot\n"
                "AWS_LEX_BOT_ALIAS_ID=package-alias\n"
                "AWS_LEX_LOCALE_ID=en_US\n",
                encoding="utf-8",
            )
            working_directory = temporary_path / "working"
            working_directory.mkdir()
            boto3_module = types.ModuleType("boto3")
            boto3_module.client = Mock(return_value=Mock())
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.dict(sys.modules, {"boto3": boto3_module}),
                patch("croii.adapters.lex.Path.cwd", return_value=working_directory),
                patch(
                    "croii.adapters.lex.__file__",
                    str(package_directory / "adapters" / "lex.py"),
                ),
            ):
                transcriber = create_transcriber(
                    "lex",
                    DEFAULT_MODELS["lex"],
                    None,
                    Path("models"),
                )

        self.assertEqual(
            transcriber.model_name,
            "AWS Lex V2 package-bot/package-alias/en_US",
        )

    def test_lex_backend_runs_from_cli(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory)
            wavs_dir = dataset_dir / "wavs"
            wavs_dir.mkdir()
            with wave.open(str(wavs_dir / "clip.wav"), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\0\0" * 16000)
            (dataset_dir / "metadata.csv").write_text(
                "clip|unused|recognized words\n",
                encoding="utf-8",
            )

            lex_client = Mock(
                return_value={
                    "inputTranscript": base64.b64encode(
                        gzip.compress(b"recognized words")
                    ).decode("ascii")
                }
            )
            boto3_module = types.ModuleType("boto3")
            boto3_module.client = Mock(
                return_value=types.SimpleNamespace(recognize_utterance=lex_client)
            )
            environment = {
                "AWS_LEX_BOT_ID": "bot-id-1234",
                "AWS_LEX_BOT_ALIAS_ID": "alias-id",
                "AWS_LEX_LOCALE_ID": "en_US",
            }
            arguments = [
                "croii",
                "--backend",
                "lex",
                "--dataset-dir",
                str(dataset_dir),
                "--limit",
                "1",
            ]

            with (
                patch.object(sys, "argv", arguments),
                patch.dict(os.environ, environment),
                patch.dict(sys.modules, {"boto3": boto3_module}),
                redirect_stdout(io.StringIO()),
            ):
                main()

        self.assertEqual(lex_client.call_count, 1)

    def test_benchmark_records_clip_timings_and_aggregate_rtf(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "clip.wav"
            with wave.open(str(audio_path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\0\0" * 16000)

            sample = AudioSample("clip", audio_path, "hello world")
            transcriber = FakeTranscriber("hello world")
            with patch("croii.benchmarking.time.perf_counter", side_effect=[10.0, 10.5]):
                result = benchmark(
                    transcriber,
                    [sample],
                    model_load_seconds=2.0,
                    device="cpu",
                )

        self.assertEqual(result.clips[0].audio_seconds, 1.0)
        self.assertEqual(result.clips[0].inference_seconds, 0.5)
        self.assertEqual(result.clips[0].rtf, 0.5)
        self.assertEqual(result.aggregate_rtf, 0.5)
        self.assertEqual(result.model_load_seconds, 2.0)
        self.assertEqual(result.wer, 0)

    def test_benchmark_cli_reports_subunit_rtf_for_faster_than_real_time(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory) / "dataset"
            wavs_dir = dataset_dir / "wavs"
            wavs_dir.mkdir(parents=True)
            with wave.open(str(wavs_dir / "clip.wav"), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\0\0" * 16000)
            (dataset_dir / "metadata.csv").write_text(
                "clip|unused|hello world\n",
                encoding="utf-8",
            )
            arguments = [
                "croii",
                "--benchmark",
                "--device",
                "cpu",
                "--dataset-dir",
                str(dataset_dir),
                "--report",
                str(Path(temporary_directory) / "report.csv"),
            ]
            output = io.StringIO()

            with (
                patch.object(sys, "argv", arguments),
                patch(
                    "croii.cli.create_transcriber",
                    return_value=FakeTranscriber("hello world"),
                ),
                patch(
                    "croii.benchmarking.time.perf_counter",
                    side_effect=[1.0, 1.1, 10.0, 10.5],
                ),
                redirect_stdout(output),
            ):
                main()

        self.assertIn("Aggregate RTF: 0.500x", output.getvalue())

    def test_rtf_estimate_stops_at_target_duration_and_clip_cap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "clip.wav"
            with wave.open(str(audio_path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\0\0" * 16000)
            samples = [
                AudioSample(f"clip-{index}", audio_path, "hello")
                for index in range(100)
            ]
            transcriber = FakeTranscriber("hello")

            with patch(
                "croii.rtf.time.perf_counter",
                side_effect=[value for _ in range(3) for value in (1.0, 1.5)],
            ):
                result = estimate_rtf(
                    transcriber,
                    samples,
                    device="cpu",
                    target_audio_seconds=2.5,
                )

        self.assertEqual(result.clip_count, 3)
        self.assertEqual(result.audio_seconds, 3.0)
        self.assertEqual(result.inference_seconds, 1.5)
        self.assertEqual(result.rtf, 0.5)
        self.assertEqual(len(transcriber.transcribed), 3)

    def test_rtf_estimate_never_processes_more_than_ten_clips(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "clip.wav"
            with wave.open(str(audio_path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\0\0" * 16000)
            samples = [
                AudioSample(f"clip-{index}", audio_path, "hello")
                for index in range(100)
            ]
            transcriber = FakeTranscriber("hello")

            with patch(
                "croii.rtf.time.perf_counter",
                side_effect=[value for _ in range(10) for value in (1.0, 1.5)],
            ):
                result = estimate_rtf(
                    transcriber,
                    samples,
                    device="cpu",
                    target_audio_seconds=1000,
                )

        self.assertEqual(result.clip_count, 10)
        self.assertEqual(len(transcriber.transcribed), 10)

    def test_rtf_cli_reports_estimate_without_evaluating_wer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory)
            wavs_dir = dataset_dir / "wavs"
            wavs_dir.mkdir()
            with wave.open(str(wavs_dir / "clip.wav"), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\0\0" * 16000)
            (dataset_dir / "metadata.csv").write_text(
                "clip|unused|hello world\n",
                encoding="utf-8",
            )
            arguments = [
                "croii-rtf",
                "--device",
                "cpu",
                "--dataset-dir",
                str(dataset_dir),
                "--sample-audio-seconds",
                "1",
            ]
            output = io.StringIO()

            with (
                patch.object(sys, "argv", arguments),
                patch(
                    "croii.rtf.create_transcriber",
                    return_value=FakeTranscriber("hello world"),
                ),
                patch(
                    "croii.rtf.time.perf_counter",
                    side_effect=[1.0, 1.1, 10.0, 10.5],
                ),
                redirect_stdout(output),
            ):
                rtf_main()

        self.assertIn("estimated RTF: 0.500x", output.getvalue())
        self.assertIn("Processed 1.0s of audio in 0.5s across 1 clips.", output.getvalue())
        self.assertNotIn("WER", output.getvalue())

    def test_audio_duration_rejects_empty_wav(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "empty.wav"
            with wave.open(str(audio_path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)

            with self.assertRaisesRegex(ValueError, "Audio contains no frames"):
                audio_duration_seconds(audio_path)

    def test_add_white_noise_uses_requested_snr_and_is_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "clip.wav"
            noisy_path = Path(temporary_directory) / "noisy.wav"
            repeated_path = Path(temporary_directory) / "repeated.wav"
            with wave.open(str(audio_path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\xe8\x03" * 4000)

            add_white_noise(audio_path, noisy_path, snr_db=20)
            add_white_noise(audio_path, repeated_path, snr_db=20)

            with wave.open(str(audio_path), "rb") as clean, wave.open(
                str(noisy_path), "rb"
            ) as noisy, wave.open(str(repeated_path), "rb") as repeated:
                clean_frames = clean.readframes(clean.getnframes())
                noisy_frames = noisy.readframes(noisy.getnframes())
                repeated_frames = repeated.readframes(repeated.getnframes())

        self.assertNotEqual(clean_frames, noisy_frames)
        self.assertEqual(noisy_frames, repeated_frames)
        clean_samples = [sample[0] for sample in struct.iter_unpack("<h", clean_frames)]
        noisy_samples = [sample[0] for sample in struct.iter_unpack("<h", noisy_frames)]
        signal_rms = math.sqrt(
            sum(sample * sample for sample in clean_samples) / len(clean_samples)
        )
        noise_rms = (
            sum(
                (noisy - clean) ** 2
                for clean, noisy in zip(clean_samples, noisy_samples, strict=True)
            )
            / len(clean_samples)
        ) ** 0.5
        measured_snr_db = 20 * math.log10(signal_rms / noise_rms)
        self.assertAlmostEqual(measured_snr_db, 20, delta=1)

    def test_benchmark_report_appends_clip_and_summary_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "clip.wav"
            with wave.open(str(audio_path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\0\0" * 16000)

            sample = AudioSample("clip", audio_path, "hello world")
            with patch("croii.benchmarking.time.perf_counter", side_effect=[1.0, 1.5]):
                result = benchmark(
                    FakeTranscriber("hello world"),
                    [sample],
                    model_load_seconds=0.25,
                    device="cpu",
                )
            report_path = Path(temporary_directory) / "report.csv"

            append_benchmark_csv(report_path, result, "test", "cpu", Path(temporary_directory))
            append_benchmark_csv(report_path, result, "test", "cpu", Path(temporary_directory))

            with report_path.open(encoding="utf-8", newline="") as report:
                reader = csv.DictReader(report)
                rows = list(reader)

        self.assertEqual(tuple(reader.fieldnames or ()), CSV_FIELDS)
        self.assertEqual(
            [row["row_type"] for row in rows],
            ["clip", "summary", "clip", "summary"],
        )
        self.assertEqual(rows[0]["clip_id"], "clip")
        self.assertEqual(rows[0]["warmup_clips"], "0")
        self.assertEqual(rows[1]["aggregate_rtf"], "0.5")
        self.assertEqual(rows[1]["model_load_seconds"], "0.25")
        self.assertNotEqual(rows[0]["run_id"], rows[2]["run_id"])

    def test_benchmark_report_records_noise_snr(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "clip.wav"
            with wave.open(str(audio_path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\0\0" * 16000)

            with patch("croii.benchmarking.time.perf_counter", side_effect=[1.0, 1.5]):
                result = benchmark(
                    FakeTranscriber("hello world"),
                    [AudioSample("clip", audio_path, "hello world")],
                    model_load_seconds=0.25,
                    device="cpu",
                    noise_snr_db=10,
                )
            report_path = Path(temporary_directory) / "report.csv"
            append_benchmark_csv(
                report_path,
                result,
                "test",
                "cpu",
                Path(temporary_directory),
                run_id="run",
            )

            with report_path.open(encoding="utf-8", newline="") as report:
                reader = csv.DictReader(report)
                rows = list(reader)

        self.assertEqual(rows[0]["noise_snr_db"], "10")
        self.assertEqual(rows[1]["noise_snr_db"], "10")

    def test_noise_test_records_clean_and_three_noisy_conditions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory) / "dataset"
            wavs_dir = dataset_dir / "wavs"
            wavs_dir.mkdir(parents=True)
            audio_path = wavs_dir / "clip.wav"
            with wave.open(str(audio_path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\xe8\x03" * 16000)
            (dataset_dir / "metadata.csv").write_text(
                "clip|unused|hello world\n",
                encoding="utf-8",
            )
            report_path = Path(temporary_directory) / "report.csv"
            transcriber = FakeTranscriber("hello world")
            arguments = [
                "croii",
                "--benchmark",
                "--noise-test",
                "--device",
                "cpu",
                "--dataset-dir",
                str(dataset_dir),
                "--report",
                str(report_path),
            ]

            with (
                patch.object(sys, "argv", arguments),
                patch("croii.cli.create_transcriber", return_value=transcriber),
                redirect_stdout(io.StringIO()),
            ):
                main()

            with report_path.open(encoding="utf-8", newline="") as report:
                rows = list(csv.DictReader(report))

        self.assertEqual(
            [row["noise_snr_db"] for row in rows],
            ["", "", "20", "20", "10", "10", "0", "0"],
        )
        self.assertEqual(
            [row["row_type"] for row in rows],
            ["clip", "summary"] * 4,
        )
        self.assertEqual(len({row["run_id"] for row in rows}), 1)
        self.assertEqual(len(transcriber.transcribed), 4)
        self.assertEqual(transcriber.transcribed[0], audio_path)
        self.assertTrue(all(path != audio_path for path in transcriber.transcribed[1:]))


if __name__ == "__main__":
    unittest.main()
