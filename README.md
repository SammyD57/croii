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

Run a NeMo ASR model:

```sh
uv run croii --backend nemo --model parakeet --limit 10 --device cpu
uv run croii --backend nemo --model canary --limit 10 --device cpu
```

Omit `--limit` to evaluate all clips. `--model` selects the model identifier
for the chosen backend; defaults are `base` for Whisper,
`facebook/wav2vec2-base-960h` for Transformers, and `parakeet` for NeMo.
`--device` can select a device such as `cpu` or `cuda`.

NeMo extracts model weights while loading. The models directory is used for
temporary files by default, avoiding small `/tmp` filesystems; override it with
`--temp-dir` if needed. The previous `--nemo-model` option remains supported
for compatibility. NeMo's internal progress display and informational logs
are disabled so the command shows only one per-clip progress bar.