# croii

Measure ASR word error rate (WER) on the included LJSpeech dataset. The
evaluator loads the dataset, runs a selected backend, and calculates WER;
model-specific loading and transcription are isolated in backend adapters.

Run Whisper:

```sh
uv run croii --model base --limit 10
```

Run the Transformers ASR pipeline with Wav2Vec2:

```sh
uv run croii --backend transformers --limit 10
uv run croii --backend transformers --model facebook/wav2vec2-base-960h --limit 10
```

Run Qwen3-ASR:

```sh
uv run croii --backend qwen --limit 10 --device cuda
uv run croii --backend qwen --model Qwen/Qwen3-ASR-1.7B --limit 10 --device cuda
```

Run a NeMo ASR model:

```sh
uv run croii --backend nemo --model parakeet --limit 10 --device cpu
uv run croii --backend nemo --model canary --limit 10 --device cpu
```

Run speech recognition through an Amazon Lex V2 bot:

```sh
cp .env.example .env
# Set your bot ID, bot alias ID, and locale in .env
uv run croii --backend lex --limit 10
```

The Lex backend loads `AWS_LEX_BOT_ID`, `AWS_LEX_BOT_ALIAS_ID`, and
`AWS_LEX_LOCALE_ID` from `.env` in the current working directory or the
`src/croii/` package directory. Keep your `.env` private; it is excluded from
Git. Add `AWS_DEFAULT_REGION=your-region` to `.env`, using the AWS region where
your Lex bot is deployed. AWS credentials continue to use the standard AWS SDK
configuration.

It sends each clip as 16 kHz, mono, 16-bit PCM and uses Lex's recognized input
transcript for WER scoring; the bot's intent response is not used. WAV clips
must be mono, 16-bit PCM. The backend resamples audio to 16 kHz when needed.
Each clip uses a fresh Lex session. For speed benchmarks, pass `--device cpu`
as the required device label; Lex runs remotely and does not use a local device.

Omit `--limit` to evaluate all clips. `--model` selects the model identifier
for the chosen backend; defaults are `base` for Whisper,
`facebook/wav2vec2-base-960h` for Transformers,
`Qwen/Qwen3-ASR-1.7B` for Qwen, and `parakeet` for NeMo. AWS Lex uses the
bot settings above instead of `--model`.
`--device` can select a device such as `cpu` or `cuda`.
Qwen3-ASR uses the `qwen-asr` package, automatically detects the device when
`--device` is omitted, and processes one clip at a time to limit memory use.

## Quick RTF estimate

Use the separate `croii-rtf` command for a quick real-time-factor estimate
without running a full evaluation or creating a benchmark report. It samples
until it has processed about 30 seconds of audio, stopping after at most 10
clips, so you do not need to choose a clip count:

```sh
uv run croii-rtf --backend whisper --model base --device cpu
uv run croii-rtf --backend qwen --device cuda
```

The command reports RTF, sampled audio duration, inference time, and model-load
time. Model loading is excluded from RTF. Adjust the target audio duration with
`--sample-audio-seconds` if needed.

## Comparing model speed

Use `--benchmark` to measure how quickly a model processes speech and append
the results to a CSV report. Real-time factor (RTF) is inference time divided
by audio duration: values below `1` mean faster than real time, while values
above `1` mean slower. Per-clip RTF and inference latency are recorded, along
with an aggregate RTF calculated from total inference and audio durations.
Model loading is measured separately and excluded from inference timings. CUDA
work is synchronized around each timed call so asynchronous GPU execution is
included in latency.

For comparisons, use the same device, dataset, and limit for each model. The
same first N available clips are selected in metadata order; missing audio is
skipped. No warm-up is performed, so the first clip is included in timings.
Clip IDs are included in each report to verify the evaluated sets match.
Benchmarking requires an explicit `--device`:

```sh
uv run croii --backend transformers --benchmark --device cpu --limit 100 --report reports/speed.csv
uv run croii --backend qwen --benchmark --device cpu --limit 100 --report reports/speed.csv
uv run croii --backend whisper --benchmark --device cpu --limit 100 --report reports/speed.csv
```

Each invocation appends per-clip rows and a summary row to the report. Choose
the same report path for all models in a comparison. The summary includes WER
and model-load time as well as aggregate RTF. Change `--limit` to use a
different benchmark size, or omit it to process all available clips.

Add `--noise-test` to include a clean baseline and three deterministic
Gaussian-noise conditions for every clip:

```sh
uv run croii --benchmark --noise-test --device cpu --limit 100 --report reports/noise.csv
```

Noise strength is specified as signal-to-noise ratio (SNR): 20 dB is light
noise, 10 dB is moderate, and 0 dB is strong. The CSV's `noise_snr_db` column
is empty for the clean baseline and contains the SNR for each noisy clip and
summary row. Noise testing requires 16-bit PCM WAV files. Benchmark reports
created before the `noise_snr_db` column was added need a new report path.

NeMo extracts model weights while loading. The models directory is used for
temporary files by default, avoiding small `/tmp` filesystems; override it with
`--temp-dir` if needed. The previous `--nemo-model` option remains supported
for compatibility. NeMo's internal progress display and informational logs
are disabled so the command shows only one per-clip progress bar.