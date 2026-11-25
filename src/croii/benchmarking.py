import csv
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from tqdm import tqdm

from .adapters.base import Transcriber
from .evaluation import AudioSample, word_error_rate


CSV_FIELDS = (
    "run_id",
    "backend",
    "model",
    "device",
    "dataset",
    "warmup_clips",
    "row_type",
    "clip_id",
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
        return self.audio_seconds / self.inference_seconds


@dataclass(frozen=True)
class BenchmarkResult:
    model_name: str
    model_load_seconds: float
    clips: list[ClipTiming]
    wer: float

    @property
    def total_audio_seconds(self) -> float:
        return sum(clip.audio_seconds for clip in self.clips)

    @property
    def total_inference_seconds(self) -> float:
        return sum(clip.inference_seconds for clip in self.clips)

    @property
    def aggregate_rtf(self) -> float:
        return self.total_audio_seconds / self.total_inference_seconds


def audio_duration_seconds(audio_path: Path) -> float:
    try:
        with wave.open(str(audio_path), "rb") as audio:
            frame_rate = audio.getframerate()
            if frame_rate <= 0:
                raise ValueError(f"Invalid audio frame rate in {audio_path}")
            return audio.getnframes() / frame_rate
    except (OSError, wave.Error) as error:
        raise ValueError(f"Could not read WAV duration for {audio_path}: {error}") from error


def synchronize_device(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)


def benchmark(
    transcriber: Transcriber,
    samples: list[AudioSample],
    model_load_seconds: float,
    device: str,
) -> BenchmarkResult:
    timings = []

    for sample in tqdm(samples, desc="Benchmarking", unit="clip"):
        duration = audio_duration_seconds(sample.audio_path)
        synchronize_device(device)
        started = time.perf_counter()
        try:
            hypothesis = transcriber.transcribe(sample.audio_path)
        except Exception as error:
            raise RuntimeError(f"Could not transcribe {sample.audio_path}: {error}") from error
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
    )


def append_benchmark_csv(
    report_path: Path,
    result: BenchmarkResult,
    backend: str,
    device: str,
    dataset: Path,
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

    run_id = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    run_id = f"{run_id}-{uuid4().hex[:8]}"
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
                    "audio_seconds": clip.audio_seconds,
                    "inference_seconds": clip.inference_seconds,
                    "clip_rtf": clip.rtf,
                }
            )
        writer.writerow(
            {
                **common,
                "row_type": "summary",
                "clip_count": len(result.clips),
                "model_load_seconds": result.model_load_seconds,
                "total_audio_seconds": result.total_audio_seconds,
                "total_inference_seconds": result.total_inference_seconds,
                "aggregate_rtf": result.aggregate_rtf,
                "wer": result.wer,
            }
        )
