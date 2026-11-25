import csv
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from .adapters.base import Transcriber


DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[1] / "LJSpeech-1.1"


@dataclass(frozen=True)
class AudioSample:
    audio_id: str
    audio_path: Path
    reference: str


@dataclass(frozen=True)
class EvaluationResult:
    model_name: str
    references: list[str]
    hypotheses: list[str]

    @property
    def wer(self) -> float:
        return word_error_rate(self.references, self.hypotheses)


def normalize(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", "", text.lower())
    return text.split()


def word_error_rate(references: list[str], hypotheses: list[str]) -> float:
    errors = 0
    word_count = 0

    for reference, hypothesis in zip(references, hypotheses, strict=True):
        reference_words = normalize(reference)
        hypothesis_words = normalize(hypothesis)
        previous = list(range(len(reference_words) + 1))

        for hypothesis_word in hypothesis_words:
            current = [previous[0] + 1]
            for index, reference_word in enumerate(reference_words, start=1):
                current.append(
                    min(
                        current[-1] + 1,
                        previous[index] + 1,
                        previous[index - 1] + (reference_word != hypothesis_word),
                    )
                )
            previous = current

        errors += previous[-1]
        word_count += len(reference_words)

    if word_count == 0:
        return 0.0 if errors == 0 else float("inf")
    return errors / word_count


def load_dataset(dataset_dir: Path, limit: int | None = None) -> list[AudioSample]:
    metadata_path = dataset_dir / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Dataset metadata not found: {metadata_path}")

    with metadata_path.open(encoding="utf-8", newline="") as metadata:
        rows = list(csv.reader(metadata, delimiter="|", quoting=csv.QUOTE_NONE))
    if not rows:
        raise ValueError(f"Dataset metadata is empty: {metadata_path}")

    malformed_rows = [index for index, row in enumerate(rows, start=1) if len(row) < 3]
    if malformed_rows:
        index = malformed_rows[0]
        raise ValueError(f"Malformed dataset row at line {index}: expected at least 3 columns")

    samples = []
    missing_audio_ids = []
    for row in rows:
        if limit is not None and len(samples) >= limit:
            break
        audio_path = dataset_dir / "wavs" / f"{row[0]}.wav"
        if not audio_path.is_file():
            missing_audio_ids.append(row[0])
            continue
        samples.append(AudioSample(audio_id=row[0], audio_path=audio_path, reference=row[2]))

    if missing_audio_ids:
        examples = ", ".join(missing_audio_ids[:5])
        remaining_count = len(missing_audio_ids) - 5
        suffix = f", and {remaining_count} more" if remaining_count > 0 else ""
        warnings.warn(
            f"Skipping {len(missing_audio_ids)} dataset entries with missing audio "
            f"(for example: {examples}{suffix}).",
            UserWarning,
            stacklevel=2,
        )
    if not samples:
        raise ValueError(f"No audio files found in dataset: {dataset_dir}")

    return samples


def evaluate(transcriber: Transcriber, samples: list[AudioSample]) -> EvaluationResult:
    references = []
    hypotheses = []

    for sample in tqdm(samples, desc="Transcribing", unit="clip"):
        try:
            hypothesis = transcriber.transcribe(sample.audio_path)
        except Exception as error:
            raise RuntimeError(f"Could not transcribe {sample.audio_path}: {error}") from error
        references.append(sample.reference)
        hypotheses.append(hypothesis)

    return EvaluationResult(transcriber.model_name, references, hypotheses)
