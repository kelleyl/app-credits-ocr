# Credits OCR

## Description

This CLAMS app extracts structured credit information from video credits sequences. It uses a two-phase pipeline:

1. **Per-frame OCR**: Samples one frame per second from each credits TimeFrame and runs a Vision Language Model (Qwen3-VL-8B) to transcribe the on-screen text.
2. **Deduplication & structuring**: Sends all per-frame OCR results to the same LLM in a text-only call to deduplicate (since rolling credits repeat across frames) and organize the results into structured JSON.

### Output format

The app produces a JSON array of credit entries, each with:

- `role` — the credit title (e.g., "Director", "Film Editor", "copyright")
- `name` — the person or company name
- `character` — (actors only) the character name

Example output:

```json
[
  {"role": "Actor", "name": "WILLIAM BRAMLEY", "character": "Hatch"},
  {"role": "Director of Photography", "name": "ROBERT HAUSER, A.S.C."},
  {"role": "copyright", "name": "C 1983 ST. LAWRENCE VALLEY ETV COUNCIL, INC."}
]
```

Copyright notices are tagged with `"role": "copyright"` for easy filtering. Watermarks and channel logos are excluded.

### Pipeline context

This app is designed to consume TimeFrame annotations from [app-swt-detection](https://github.com/clamsproject/app-swt-detection) with label `Credits`. The typical pipeline is:

1. **app-swt-detection** — identifies video scenes containing text, including credits sequences
2. **app-credits-ocr** (this app) — extracts structured credit metadata from those sequences

## User instruction

General user instructions for CLAMS apps are available at [CLAMS Apps documentation](https://apps.clams.ai/clamsapp).

### System requirements

- **GPU**: Required. Qwen3-VL-8B needs ~16GB VRAM in bfloat16.
- **Platform**: Linux with CUDA support (tested on NVIDIA RTX A6000)
- **Memory**: 32GB+ system RAM recommended

### Configurable runtime parameters

For the full list of parameters, please refer to the app metadata from the [CLAMS App Directory](https://apps.clams.ai) or the [`metadata.py`](metadata.py) file in this repository.

Key parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `label` | string | `Credits` | TimeFrame label to filter for (case-insensitive) |
| `appUri` | string | | Filter TimeFrames by upstream app URI |
| `modelName` | string | `Qwen/Qwen3-VL-8B-Instruct` | HuggingFace model path |
| `ocrPrompt` | string | (built-in) | Prompt for per-frame OCR |
| `deduplicationPrompt` | string | (built-in) | Prompt for deduplication/structuring |
| `maxNewTokens` | integer | `512` | Max tokens per OCR generation |

### Running the app

#### Using Docker

```bash
docker build -t app-credits-ocr .
docker run --gpus device=0 -p 5000:5000 -v /path/to/cache:/cache app-credits-ocr
```

#### Using CLI

```bash
python3 cli.py --label Credits input.mmif output.mmif
```

#### Making requests

```bash
curl -X POST http://localhost:5000/annotate \
  -H 'Content-Type: application/json' \
  -d @input.mmif
```

### Performance

- ~2-3 seconds per frame for VLM OCR
- ~5-8 seconds for the deduplication call (one text-only LLM call per TimeFrame, roughly constant regardless of input size)
- A typical 10-second credits sequence (10 frames) takes ~30 seconds total
