# Final_Brain — Smart OCR Document Verification API

A production-style **FastAPI backend** for document verification that combines **OCR, rule-based extraction, fraud detection, validation pipelines, caching, and optional LLM fallback**.

Built for real-world use cases such as:

* KYC onboarding
* PAN / Aadhaar verification
* Identity document intake
* Suspicious upload detection
* Automated back-office review workflows

---

## Core Features

### OCR Engine

* PaddleOCR powered text extraction
* PDF to image conversion
* Multi-pass OCR strategy (fast + quality retries)
* Confidence thresholds and weak-text recovery
* Angle classification support

### Document Intelligence

* Detects document type
* Extracts structured fields (name, DOB, ID numbers, etc.)
* PAN and Aadhaar focused validators
* Semantic comparison / matching utilities
* Field confidence scoring

### Fraud & Forensics

* Blur detection
* Screenshot / synthetic upload signals
* Clone / tamper style heuristics
* Noise / compression anomalies
* Text alignment inconsistencies
* Font inconsistency checks
* Risk signal generation + fraud score

### Performance Engineering

* SHA256 fingerprint based caching
* Persisted job results as JSON
* Config-driven thresholds
* Async FastAPI architecture
* Logs + health endpoints

### Optional AI Layer

* Ollama integration for fallback extraction
* Hybrid extraction mode support

---

## Tech Stack

* **Backend:** FastAPI
* **OCR:** PaddleOCR / PaddlePaddle
* **Image Processing:** OpenCV, Pillow
* **Validation / Scoring:** Python services layer
* **PDF Processing:** pdf2image
* **LLM (Optional):** Ollama
* **Server:** Uvicorn

---

## Project Structure

```text
Final_Brain/
└── backend/
    ├── main.py                # FastAPI app entry
    ├── core/                 # config + logging
    ├── models/               # pydantic schemas
    ├── routers/              # API routes
    ├── services/             # OCR / validators / forensics / scoring
    ├── logs/                 # runtime logs
    ├── results/              # saved job outputs
    └── requirements.txt
```

---

## API Endpoints

### Health

* `GET /api/health`
* `GET /api/health/ready`

### Verification

* `POST /api/verify/...`

(See router implementations for complete route list.)

---

## Quick Start

### 1. Clone Repo

```bash
git clone <your-repo-url>
cd Final_Brain/backend
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Server

```bash
uvicorn main:app --reload
```

### 4. Open Docs

```text
http://127.0.0.1:8000/docs
```

---

## Configuration

Environment/config values are managed in:

```text
backend/core/config.py
```

Examples:

* Upload size limits
* OCR confidence thresholds
* GPU on/off
* Cache settings
* Fraud thresholds
* API key protection
* LLM fallback mode

---

## Why This Project Stands Out

Unlike basic OCR demos, this system is built like an **operations-grade verification engine**:

* Extracts text
  n- Understands fields
* Scores trustworthiness
* Flags suspicious uploads
* Returns structured responses
* Designed for automation workflows

---

## Example Use Cases

* Fintech KYC intake
* HR document onboarding
* Insurance document checks
* Admin back-office automation
* Identity fraud screening

---

## Future Improvements

* Frontend dashboard
* Queue workers (Celery / Redis)
* Database persistence
* Audit trails
* Human review panel
* Multi-language OCR
* Cloud deployment

---

## Author

Built as a serious portfolio-grade backend project demonstrating:

* FastAPI architecture
* OCR systems engineering
* Fraud detection thinking
* API design
* Configurable production logic

---

## License

MIT (or choose your preferred license)
