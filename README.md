# PII Detection System

Pre-LLM prompt scanning for Cursor. Detects and redacts personally identifiable information (PII) **before** a prompt is sent to an AI model.

Built as three layers working together:

| Layer | Role | Location |
| --- | --- | --- |
| **Hook** | Intercepts the Cursor prompt and blocks/redacts if PII is found | `cursor_hook/` |
| **Inference** | Hybrid detection (regex first, NER fills gaps) | `server/` |
| **Model** | Fine-tuned DeBERTa NER model | [Hugging Face](https://huggingface.co/elinajain05/pii_ner_model) |

Goal: sensitive data should not leave the local machine to an untrusted LLM or third-party server.

---

## Detected entities

The system reports these entity types:

| Type | Example |
| --- | --- |
| `PAN` | `ABCDE1234F` |
| `AADHAAR` | `1234 5678 9012` |
| `DATE` | `15/08/1990` |
| `PERSON` | `Rahul Sharma` |
| `IFSC` | `HDFC0001234` |
| `ADDRESS` | `42 MG Road, Bangalore` |
| `PHONE` | `+91 98765 43210` |
| `EMAIL` | `user@example.com` |
| `ORG` | `Infosys Ltd` |
| `PASSPORT` | `A1234567` |
| `DRIVING_LICENCE` | `KA01 20190001234` |
| `VOTER_ID` | `ABC1234567` |
| `BANK_ACCOUNT` | `123456789012` |
| `CREDIT_CARD` | `4111 1111 1111 1111` |
| `UPI_ID` | `name@oksbi` |

More detail on the pipeline: [`docs/PII-Detection-Process.md`](docs/PII-Detection-Process.md).

---

## Prerequisites

- Python 3.9+
- Git
- Hugging Face CLI (to download the model): `pip install huggingface_hub`

---

## Setup

### 1. Clone and create a virtualenv

```bash
git clone https://github.com/YOUR_USERNAME/pii-model.git
cd pii-model

python3 -m venv .venv
source .venv/bin/activate
pip install -r server/requirements.txt
```

### 2. Download the model

```bash
huggingface-cli download elinajain05/pii_ner_model \
  --local-dir ./storage/models/ner_model
```

Or set `PII_MODEL_PATH` to any local folder that contains `config.json` and `model.safetensors`.

### 3. Start the inference server

```bash
export PII_MODEL_PATH="$(pwd)/storage/models/ner_model"
./scripts/start-pii-server.sh
```

Or equivalently:

```bash
export PII_MODEL_PATH="$(pwd)/storage/models/ner_model"
python -m uvicorn server.main:app --host 127.0.0.1 --port 8000
```

Check health:

```bash
curl http://127.0.0.1:8000/health
```

Expected when the model loaded correctly:

```json
{"status":"ok","model_loaded":true}
```

---

## API

### `POST /v1/pii/detect`

```bash
curl -X POST http://127.0.0.1:8000/v1/pii/detect \
  -H "Content-Type: application/json" \
  -d '{"text":"Contact Rahul at user@example.com or +91 9876543210. PAN ABCDE1234F."}'
```

Response shape:

```json
{
  "entities": [
    {
      "type": "EMAIL",
      "value": "user@example.com",
      "start": 18,
      "end": 34,
      "risk_score": 0.95
    }
  ]
}
```

### `GET /health`

Returns service status and whether the NER model loaded.

Interactive docs (while the server is running): [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## Cursor hook

The hook runs on `beforeSubmitPrompt`. If PII is detected, the prompt is blocked and a redacted version is shown to the user.

1. Keep the server running on `http://localhost:8000`.
2. Install hook dependencies:

```bash
pip install -r cursor_hook/requirements.txt
```

3. Point Cursor at the hook (example: project or user `.cursor/hooks.json`):

```json
{
  "version": 1,
  "hooks": {
    "beforeSubmitPrompt": [
      {
        "command": "python /ABSOLUTE/PATH/TO/pii-model/cursor_hook/hook.py"
      }
    ]
  }
}
```

On failure the hook fails open (`continue: true`) so Cursor is not stuck if the server is down. Logs go to `cursor_hook/hook.log`.

---

## Project layout

```
pii-model/
├── cursor_hook/          # Cursor beforeSubmitPrompt hook
├── docs/                 # Design and pipeline notes
├── scripts/              # Server and finetune helpers
├── server/               # FastAPI PII inference service
│   ├── main.py
│   ├── config.py
│   └── modules/pii/      # Detect API, hybrid detector, refinement
├── storage/models/       # Local model directory (download into here)
├── tests/                # API and detection tests
└── training/             # Fine-tune dependencies / scripts
```

---

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `PII_MODEL_PATH` | local path in `server/config.py` | Directory with the NER model files |
| `PORT` | `8000` | Uvicorn port |

---

## Tests

With the server deps installed and (optionally) a model at `PII_MODEL_PATH`:

```bash
source .venv/bin/activate
pip install pytest
pytest tests/ -q
```

Some tests exercise regex-style detections even without the full model loaded; others expect a real model path.

---

## Model

Fine-tuned DeBERTa NER weights live on Hugging Face:

**https://huggingface.co/elinajain05/pii_ner_model**

Inference runs structured regex first (PAN, Aadhaar, IFSC, UPI, email, phone, date, …), then the NER model fills remaining gaps (names, orgs, addresses). Regex wins on overlap.

---

## License

Add a license of your choice before publishing publicly.
