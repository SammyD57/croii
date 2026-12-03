import base64
import binascii
import gzip
import os
import struct
import wave
import zlib
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv


LEX_SAMPLE_RATE = 16000
LEX_REQUEST_CONTENT_TYPE = "audio/l16; rate=16000; channels=1"


def _read_lex_audio(audio_path: Path) -> bytes:
    try:
        with wave.open(str(audio_path), "rb") as audio:
            if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
                raise ValueError(
                    f"AWS Lex requires mono, 16-bit PCM WAV audio: {audio_path}"
                )
            sample_rate = audio.getframerate()
            if sample_rate <= 0:
                raise ValueError(f"Invalid WAV sample rate in {audio_path}")
            frames = audio.readframes(audio.getnframes())
    except (OSError, wave.Error) as error:
        raise ValueError(f"Could not read WAV audio for AWS Lex at {audio_path}: {error}") from error

    sample_count = len(frames) // 2
    if sample_count == 0:
        raise ValueError(f"Cannot transcribe empty audio: {audio_path}")
    if sample_rate == LEX_SAMPLE_RATE:
        return frames

    samples = [sample[0] for sample in struct.iter_unpack("<h", frames)]
    output_count = round(sample_count * LEX_SAMPLE_RATE / sample_rate)
    output = bytearray(output_count * 2)
    for output_index in range(output_count):
        source_position = output_index * sample_rate / LEX_SAMPLE_RATE
        left_index = min(int(source_position), sample_count - 1)
        right_index = min(left_index + 1, sample_count - 1)
        fraction = source_position - left_index
        left_sample = samples[left_index]
        right_sample = samples[right_index]
        sample = round(left_sample + (right_sample - left_sample) * fraction)
        struct.pack_into("<h", output, output_index * 2, sample)
    return bytes(output)


def _decode_transcript(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"AWS Lex returned no input transcript: {value!r}")

    try:
        compressed = base64.b64decode(value, validate=True)
        transcript = gzip.decompress(compressed).decode("utf-8")
    except (binascii.Error, EOFError, OSError, UnicodeDecodeError, zlib.error) as error:
        raise RuntimeError("AWS Lex returned an invalid compressed input transcript") from error
    if not transcript:
        raise RuntimeError("AWS Lex returned an empty input transcript")
    return transcript


class LexTranscriber:
    def __init__(self) -> None:
        dotenv_paths = (
            Path.cwd() / ".env",
            Path(__file__).resolve().parents[1] / ".env",
        )
        for dotenv_path in dict.fromkeys(dotenv_paths):
            load_dotenv(dotenv_path)
        configuration = {
            "AWS_LEX_BOT_ID": os.environ.get("AWS_LEX_BOT_ID"),
            "AWS_LEX_BOT_ALIAS_ID": os.environ.get("AWS_LEX_BOT_ALIAS_ID"),
            "AWS_LEX_LOCALE_ID": os.environ.get("AWS_LEX_LOCALE_ID"),
        }
        missing = [name for name, value in configuration.items() if not value]
        if missing:
            raise RuntimeError(
                "AWS Lex requires environment variables: " + ", ".join(missing)
            )

        self.bot_id = configuration["AWS_LEX_BOT_ID"]
        self.bot_alias_id = configuration["AWS_LEX_BOT_ALIAS_ID"]
        self.locale_id = configuration["AWS_LEX_LOCALE_ID"]
        try:
            import boto3

            self.client = boto3.client("lexv2-runtime")
        except ImportError as error:
            raise RuntimeError("The AWS Lex backend requires the 'boto3' package") from error
        except Exception as error:
            raise RuntimeError(f"Could not create AWS Lex runtime client: {error}") from error

        self.model_name = f"AWS Lex V2 {self.bot_id}/{self.bot_alias_id}/{self.locale_id}"

    def transcribe(self, audio_path: Path) -> str:
        try:
            response = self.client.recognize_utterance(
                botId=self.bot_id,
                botAliasId=self.bot_alias_id,
                localeId=self.locale_id,
                sessionId=str(uuid4()),
                requestContentType=LEX_REQUEST_CONTENT_TYPE,
                responseContentType="text/plain; charset=utf-8",
                inputStream=_read_lex_audio(audio_path),
            )
        except Exception as error:
            raise RuntimeError(f"AWS Lex failed: {error}") from error
        return _decode_transcript(response.get("inputTranscript"))
