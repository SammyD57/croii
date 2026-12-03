import argparse
import sys
import time
from pathlib import Path

from .adapters import DEFAULT_MODELS, create_transcriber
from .benchmarking import (
    NOISE_SNR_LEVELS_DB,
    append_benchmark_csv,
    benchmark,
    new_run_id,
    synchronize_device,
)
from .evaluation import DEFAULT_DATASET_DIR, evaluate, load_dataset


MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure ASR word error rate on LJSpeech.")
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
    parser.add_argument("--limit", type=int, help="Transcribe only the first N clips.")
    parser.add_argument("--device", help="Device to use, such as cpu or cuda.")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help=(
            "Measure real-time factor (RTF < 1 is faster than real time) "
            "and append timings to CSV."
        ),
    )
    parser.add_argument(
        "--noise-test",
        action="store_true",
        help="With --benchmark, also test Gaussian noise at 20, 10, and 0 dB SNR.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("benchmark-results.csv"),
        help="CSV report path used with --benchmark (default: benchmark-results.csv).",
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directory for NeMo model extraction (default: models directory).",
    )
    return parser


def resolve_model_name(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    if args.backend == "nemo":
        if args.nemo_model is not None and args.model not in (None, args.nemo_model):
            parser.error("--model and --nemo-model must select the same NeMo model")
        model_name = args.nemo_model or args.model or DEFAULT_MODELS["nemo"]
    elif args.backend == "lex":
        if args.model is not None:
            parser.error("AWS Lex bot configuration is read from AWS_LEX_* environment variables")
        if args.nemo_model is not None:
            parser.error("--nemo-model requires --backend nemo")
        model_name = DEFAULT_MODELS["lex"]
    else:
        if args.nemo_model is not None:
            parser.error("--nemo-model requires --backend nemo")
        return args.model or DEFAULT_MODELS[args.backend]
    return model_name


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.benchmark and args.device is None:
        parser.error("--benchmark requires --device so comparisons use an explicit device")
    if args.noise_test and not args.benchmark:
        parser.error("--noise-test requires --benchmark")

    model_name = resolve_model_name(args, parser)
    try:
        samples = load_dataset(args.dataset_dir, args.limit)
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
        if args.benchmark:
            synchronize_device(args.device)
        model_load_seconds = time.perf_counter() - model_load_started
        if args.benchmark:
            run_id = new_run_id()
            noise_levels = (None, *NOISE_SNR_LEVELS_DB) if args.noise_test else (None,)
            results = []
            for noise_snr_db in noise_levels:
                result = benchmark(
                    transcriber,
                    samples,
                    model_load_seconds,
                    args.device,
                    noise_snr_db=noise_snr_db,
                )
                append_benchmark_csv(
                    args.report,
                    result,
                    args.backend,
                    args.device,
                    args.dataset_dir,
                    run_id=run_id,
                )
                results.append(result)
            result = results[0]
        else:
            result = evaluate(transcriber, samples)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    print(f"{result.model_name} WER: {result.wer:.2%}")
    if args.benchmark and args.noise_test:
        for noise_snr_db, noise_result in zip(NOISE_SNR_LEVELS_DB, results[1:], strict=True):
            print(f"WER at {noise_snr_db} dB SNR: {noise_result.wer:.2%}")
    if args.benchmark:
        print(
            f"Aggregate RTF: {result.aggregate_rtf:.3f}x "
            f"({result.total_audio_seconds:.1f}s audio / "
            f"{result.total_inference_seconds:.1f}s inference)"
        )
        print(f"Model load time: {result.model_load_seconds:.2f}s")
        print(f"Benchmark report: {args.report}")


if __name__ == "__main__":
    main()
