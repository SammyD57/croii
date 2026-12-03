import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from .adapters import DEFAULT_MODELS, create_transcriber
from .adapters.base import Transcriber
from .benchmarking import audio_duration_seconds, synchronize_device
from .cli import MODELS_DIR, resolve_model_name
from .evaluation import AudioSample, DEFAULT_DATASET_DIR, load_dataset


DEFAULT_SAMPLE_AUDIO_SECONDS = 30.0
MAX_SAMPLE_CLIPS = 10


@dataclass(frozen=True)
class RtfEstimate:
    model_name: str
    clip_count: int
    audio_seconds: float
    inference_seconds: float

    @property
    def rtf(self) -> float:
        return self.inference_seconds / self.audio_seconds


def estimate_rtf(
    transcriber: Transcriber,
    samples: list[AudioSample],
    device: str,
    target_audio_seconds: float = DEFAULT_SAMPLE_AUDIO_SECONDS,
) -> RtfEstimate:
    audio_seconds = 0.0
    inference_seconds = 0.0
    clip_count = 0

    sampled_clips = samples[:MAX_SAMPLE_CLIPS]
    with tqdm(
        total=len(sampled_clips),
        desc="Estimating RTF",
        unit="clip",
    ) as progress:
        for sample in sampled_clips:
            duration = audio_duration_seconds(sample.audio_path)
            synchronize_device(device)
            started = time.perf_counter()
            try:
                transcriber.transcribe(sample.audio_path)
            except Exception as error:
                raise RuntimeError(
                    f"Could not transcribe {sample.audio_path}: {error}"
                ) from error
            synchronize_device(device)
            elapsed = time.perf_counter() - started
            if elapsed <= 0:
                raise RuntimeError(f"Invalid inference duration for {sample.audio_path}")

            audio_seconds += duration
            inference_seconds += elapsed
            clip_count += 1
            progress.update()
            if audio_seconds >= target_audio_seconds:
                break

    if clip_count == 0:
        raise ValueError("No audio clips were selected for RTF estimation")

    return RtfEstimate(
        model_name=transcriber.model_name,
        clip_count=clip_count,
        audio_seconds=audio_seconds,
        inference_seconds=inference_seconds,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quickly estimate ASR real-time factor using an automatic audio sample."
    )
    parser.add_argument(
        "--backend",
        choices=tuple(DEFAULT_MODELS),
        default="whisper",
        help="ASR library to use (default: whisper).",
    )
    parser.add_argument("--model", help="Model name or identifier for the selected backend.")
    parser.add_argument(
        "--nemo-model",
        choices=("parakeet", "canary"),
        help="Legacy NeMo model selector; prefer --model.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="LJSpeech directory containing metadata.csv and wavs/.",
    )
    parser.add_argument(
        "--device",
        required=True,
        help="Device to use, such as cpu or cuda.",
    )
    parser.add_argument(
        "--sample-audio-seconds",
        type=float,
        default=DEFAULT_SAMPLE_AUDIO_SECONDS,
        help=(
            "Audio duration to sample before stopping (default: "
            f"{DEFAULT_SAMPLE_AUDIO_SECONDS:g} seconds; at most {MAX_SAMPLE_CLIPS} clips)."
        ),
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directory for NeMo model extraction (default: models directory).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.sample_audio_seconds <= 0:
        parser.error("--sample-audio-seconds must be positive")
    model_name = resolve_model_name(args, parser)

    try:
        samples = load_dataset(args.dataset_dir)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    try:
        model_load_started = time.perf_counter()
        transcriber = create_transcriber(
            args.backend,
            model_name,
            args.device,
            args.temp_dir,
        )
        synchronize_device(args.device)
        model_load_seconds = time.perf_counter() - model_load_started
        result = estimate_rtf(
            transcriber,
            samples,
            args.device,
            target_audio_seconds=args.sample_audio_seconds,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    print(f"{result.model_name} estimated RTF: {result.rtf:.3f}x")
    print(
        f"Processed {result.audio_seconds:.1f}s of audio in "
        f"{result.inference_seconds:.1f}s across {result.clip_count} clips."
    )
    print(f"Model load time: {model_load_seconds:.2f}s")
    if result.rtf < 1:
        print("Faster than real time.")
    else:
        print("Slower than real time.")


if __name__ == "__main__":
    main()
