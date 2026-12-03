import csv
import math
import random
import struct
import tempfile
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from tqdm import tqdm

from .adapters.base import Transcriber
from .evaluation import AudioSample, word_error_rate


NOISE_SNR_LEVELS_DB = (20, 10, 0)

CSV_FIELDS = (
    "run_id",
    "backend",
    "model",
    "device",
    "dataset",
    "warmup_clips",
    "row_type",
    "clip_id",
    "noise_snr_db",
    "clip_count",
    "audio_seconds",
    "inference_seconds",
    "clip_rtf",
    "model_load_seconds",
    "total_audio_seconds",
    "total_inference_seconds",
    "aggregate_rtf",
    "wer",
)


@dataclass(frozen=True)
class ClipTiming:
    sample: AudioSample
    hypothesis: str
    audio_seconds: float
    inference_seconds: float

    @property
    def rtf(self) -> float:
        return self.inference_seconds / self.audio_seconds


@dataclass(frozen=True)
class BenchmarkResult:
    model_name: str
    model_load_seconds: float
    clips: list[ClipTiming]
    wer: float
    noise_snr_db: int | None = None

    @property
    def total_audio_seconds(self) -> float:
        return sum(clip.audio_seconds for clip in self.clips)

    @property
    def total_inference_seconds(self) -> float:
        return sum(clip.inference_seconds for clip in self.clips)

    @property
    def aggregate_rtf(self) -> float:
        return self.total_inference_seconds / self.total_audio_seconds


def audio_duration_seconds(audio_path: Path) -> float:
    try:
        with wave.open(str(audio_path), "rb") as audio:
            frame_rate = audio.getframerate()
            if frame_rate <= 0:
                raise ValueError(f"Invalid audio frame rate in {audio_path}")
            duration = audio.getnframes() / frame_rate
            if duration <= 0:
                raise ValueError(f"Audio contains no frames: {audio_path}")
            return duration
    except (OSError, wave.Error) as error:
        raise ValueError(f"Could not read WAV duration for {audio_path}: {error}") from error


def synchronize_device(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)


def add_white_noise(audio_path: Path, output_path: Path, snr_db: int) -> None:
    try:
        with wave.open(str(audio_path), "rb") as audio:
            parameters = audio.getparams()
            if audio.getsampwidth() != 2:
                raise ValueError(
                    f"Noise testing requires 16-bit PCM audio: {audio_path}"
                )
            frames = audio.readframes(audio.getnframes())
    except (OSError, wave.Error) as error:
        raise ValueError(f"Could not read WAV audio for noise testing at {audio_path}: {error}") from error

    sample_count = len(frames) // 2
    if sample_count == 0:
        raise ValueError(f"Cannot add noise to empty audio: {audio_path}")

    signal_rms = math.sqrt(
        sum(sample * sample for (sample,) in struct.iter_unpack("<h", frames))
        / sample_count
    )
    noise_rms = max(signal_rms, 1.0) / (10 ** (snr_db / 20))
    generator = random.Random(f"{audio_path.stem}:{snr_db}")
    noisy_frames = bytearray(len(frames))

    for index, (sample,) in enumerate(struct.iter_unpack("<h", frames)):
        noisy_sample = round(sample + generator.gauss(0.0, noise_rms))
        noisy_sample = max(-32768, min(32767, noisy_sample))
        struct.pack_into("<h", noisy_frames, index * 2, noisy_sample)

    try:
        with wave.open(str(output_path), "wb") as audio:
            audio.setparams(parameters)
            audio.writeframes(noisy_frames)
    except (OSError, wave.Error) as error:
        raise ValueError(
            f"Could not write noisy WAV audio to {output_path}: {error}"
        ) from error


def benchmark(
    transcriber: Transcriber,
    samples: list[AudioSample],
    model_load_seconds: float,
    device: str,
    noise_snr_db: int | None = None,
) -> BenchmarkResult:
    timings = []

    with tempfile.TemporaryDirectory(prefix="croii-noise-") as temporary_directory:
        for index, sample in enumerate(tqdm(samples, desc="Benchmarking", unit="clip")):
            duration = audio_duration_seconds(sample.audio_path)
            transcription_path = sample.audio_path
            if noise_snr_db is not None:
                transcription_path = Path(temporary_directory) / f"{index}.wav"
                add_white_noise(sample.audio_path, transcription_path, noise_snr_db)

            synchronize_device(device)
            started = time.perf_counter()
            try:
                hypothesis = transcriber.transcribe(transcription_path)
            except Exception as error:
                raise RuntimeError(
                    f"Could not transcribe {transcription_path}: {error}"
                ) from error
            synchronize_device(device)
            inference_seconds = time.perf_counter() - started
            if inference_seconds <= 0:
                raise RuntimeError(f"Invalid inference duration for {sample.audio_path}")

            timings.append(
                ClipTiming(
                    sample=sample,
                    hypothesis=hypothesis,
                    audio_seconds=duration,
                    inference_seconds=inference_seconds,
                )
            )

    return BenchmarkResult(
        model_name=transcriber.model_name,
        model_load_seconds=model_load_seconds,
        clips=timings,
        wer=word_error_rate(
            [clip.sample.reference for clip in timings],
            [clip.hypothesis for clip in timings],
        ),
        noise_snr_db=noise_snr_db,
    )


def new_run_id() -> str:
    run_id = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    return f"{run_id}-{uuid4().hex[:8]}"


def append_benchmark_csv(
    report_path: Path,
    result: BenchmarkResult,
    backend: str,
    device: str,
    dataset: Path,
    run_id: str | None = None,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    has_content = report_path.exists() and report_path.stat().st_size > 0
    if has_content:
        with report_path.open(encoding="utf-8", newline="") as report:
            existing_fields = next(csv.reader(report), [])
        if tuple(existing_fields) != CSV_FIELDS:
            raise ValueError(
                f"Benchmark CSV has an incompatible header: {report_path}"
            )

    run_id = run_id or new_run_id()
    common = {
        "run_id": run_id,
        "backend": backend,
        "model": result.model_name,
        "device": device,
        "dataset": str(dataset.resolve()),
        "warmup_clips": 0,
    }

    with report_path.open("a", encoding="utf-8", newline="") as report:
        writer = csv.DictWriter(report, fieldnames=CSV_FIELDS)
        if not has_content:
            writer.writeheader()
        for clip in result.clips:
            writer.writerow(
                {
                    **common,
                    "row_type": "clip",
                    "clip_id": clip.sample.audio_id,
                    "noise_snr_db": result.noise_snr_db,
                    "audio_seconds": clip.audio_seconds,
                    "inference_seconds": clip.inference_seconds,
                    "clip_rtf": clip.rtf,
                }
            )
        writer.writerow(
            {
                **common,
                "row_type": "summary",
                "noise_snr_db": result.noise_snr_db,
                "clip_count": len(result.clips),
                "model_load_seconds": result.model_load_seconds,
                "total_audio_seconds": result.total_audio_seconds,
                "total_inference_seconds": result.total_inference_seconds,
                "aggregate_rtf": result.aggregate_rtf,
                "wer": result.wer,
            }
        )
