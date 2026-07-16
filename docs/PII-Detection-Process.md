# PII Detection System — How We Built It

**A guide to the hook, inference, and model layers working together**

---

Goal: The PII should not reach the LLM or any third party untrusted server.

## What We Built

We built a three-part system that scans every Cursor prompt **before** it reaches an AI model. If personal or sensitive information is found, the prompt is blocked and a cleaned version is shown to the user.

The system is split into three layers:


| Layer            | Role                                                                      | Where it lives                      |
| ---------------- | ------------------------------------------------------------------------- | ----------------------------------- |
| **1. Hook**      | Catches the prompt inside Cursor and decides whether to allow or block it | `cursor_hook/`                      |
| **2. Inference** | Runs detection, cleans up results, and returns a final list of entities   | `server/`                           |
| **3. Model**     | A fine-tuned DeBERTa model trained to spot sensitive text in prompts      | External model bundle + `training/` |


---

## End-to-End Flow

```
User types a prompt in Cursor
        │
        ▼
┌───────────────────────────────────────┐
│  LAYER 1 — Hook                       │
│  Cursor fires "beforeSubmitPrompt"    │
│  hook.py reads the prompt             │
│  sends it to the inference server     │
└───────────────────┬───────────────────┘
                    │  POST /v1/pii/detect
                    ▼
┌───────────────────────────────────────┐
│  LAYER 2 — Inference Server           │
│  Receives text                        │
│  1) Regex + labeled fields first      │
│     (IDs, email, phone, date, …)      │
│  2) Forwards text to the model        │
└───────────────────┬───────────────────┘
                    │
                    ▼
┌───────────────────────────────────────┐
│  LAYER 3 — Fine-tuned DeBERTa Model   │
│  Reads the text word by word          │
│  Marks spans as PERSON, ORG, etc.     │
│  Returns raw detections to inference  │
└───────────────────┬───────────────────┘
                    │
                    ▼
┌───────────────────────────────────────┐
│  LAYER 2 — Inference Server           │
│  Refines model output                 │
│  Keeps model spans only in gaps       │
│  (regex/labeled wins on overlaps)     │
│  Returns entity list to the hook      │
└───────────────────┬───────────────────┘
                    │
                    ▼
┌───────────────────────────────────────┐
│  LAYER 1 — Hook                       │
│  Receives entity list                 │
│  Masks each value → [TYPE] placeholders│
│  Returns response to Cursor           │
│  (block + redacted prompt, or allow)  │
└───────────────────────────────────────┘
```

---

### What the model detects natively

The model is trained on nine broad categories. The inference layer then splits and refines these into the fifteen specific types listed below.


| Model category | What it covers                  |
| -------------- | ------------------------------- |
| PERSON         | People's names                  |
| USERNAME       | Usernames (treated as names)    |
| EMAIL          | Email addresses                 |
| PHONE          | Phone numbers                   |
| ADDRESS        | Physical addresses              |
| DATE_TIME      | Dates (mapped to DATE)          |
| ID_NUMBER      | Government and financial IDs    |
| CREDENTIAL     | Login or account credentials    |
| ORGANIZATION   | Company or org names            |


---

## Entities the System Can Find

After the model and inference layer work together, the system reports these **15 entity types**:


| #   | Entity              | Example                 |
| --- | ------------------- | ----------------------- |
| 1   | **PAN**             | `ABCDE1234F`            |
| 2   | **Aadhaar**         | `1234 5678 9012`        |
| 3   | **Date**            | `15/08/1990`            |
| 4   | **Person**          | `Rahul Sharma`          |
| 5   | **IFSC**            | `HDFC0001234`           |
| 6   | **Address**         | `42 MG Road, Bangalore` |
| 7   | **Phone**           | `+91 98765 43210`       |
| 8   | **Email**           | `user@example.com`      |
| 9   | **Organization**    | `Infosys Ltd`           |
| 10  | **Passport**        | `A1234567`              |
| 11  | **Driving Licence** | `KA01 20190001234`      |
| 12  | **Voter ID**        | `ABC1234567`            |
| 13  | **Bank Account**    | `123456789012`          |
| 14  | **Credit Card**     | `4111 1111 1111 1111`   |
| 15  | **UPI ID**          | `name@oksbi`            |


---

---

*To run the system: start the inference server (`./scripts/start-pii-server.sh`), install the hook in `.cursor/hooks.json`, and ensure the trained model is at the path set in `PII_MODEL_PATH`.*