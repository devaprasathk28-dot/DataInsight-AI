# DataInsight AI — Installation & Setup Guide

This guide provides step-by-step instructions for installing, configuring, and running **DataInsight AI (v1.0-RC)** across Windows, macOS, and Linux environments.

---

## 1. System Prerequisites

Before starting, ensure your system meets the following requirements:

| Component | Required Version | Recommended Version | Verification Command |
| :--- | :--- | :--- | :--- |
| **Python** | 3.11 – 3.14 (64-bit) | Python 3.11.x or 3.12.x | `python --version` |
| **Node.js** | 18.x – 22.x | Node.js 20 LTS or 22 LTS | `node --version` |
| **npm** | 9.x+ | npm 10.x+ | `npm --version` |
| **Operating System** | Windows 10/11, macOS 12+, Linux (Ubuntu 20.04+) | Any modern 64-bit OS | — |
| **Memory (RAM)** | 8 GB minimum | 16 GB+ for heavy ML benchmarks | — |
| **Disk Space** | 2 GB available | 5 GB+ for dataset caches & models | — |

> [!IMPORTANT]
> **Verification Scope & Clean-Install Notice**: The commands, dependency versions, and startup procedures documented in this guide have been verified against the active development environment and checked against codebase manifests (`requirements.txt`, `frontend/package.json`). An end-to-end clean installation on an isolated, fresh machine has not yet been executed in this release candidate phase.

---

## 2. Repository & Workspace Setup

Clone or download the project into your local directory:

```bash
# Navigate to the project root
cd "Dataset Quality Score Predictor"
```

Verify the presence of key top-level files:
- `requirements.txt` (Backend Python dependencies)
- `frontend/package.json` (Frontend React/Vite dependencies)
- `.env.example` (Environment configuration template)
- `src/api.py` (FastAPI backend entry point)
- `data/synthetic_dataset.csv` (Sample benchmark dataset for testing and demonstration)

> [!NOTE]
> **Clean Database Initialization**: To ensure reproducible installations and prevent accidental distribution of local developer paths or test records, runtime SQLite databases (`data/registry.db`, `model_lifecycle.db`) are excluded from repository distribution. When you first launch the backend API, DataInsight AI automatically initializes a clean, pristine SQLite database with all 56 required schema tables.

---

## 3. Backend Virtual Environment & Dependencies

It is strongly recommended to isolate Python dependencies within a dedicated virtual environment.

### Step 3.1: Create Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
```

**macOS / Linux (Bash):**
```bash
python3 -m venv venv
```

### Step 3.2: Activate Virtual Environment

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```
*(If script execution is disabled in PowerShell, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first).*

**Windows (Command Prompt):**
```cmd
venv\Scripts\activate.bat
```

**macOS / Linux (Bash/Zsh):**
```bash
source venv/bin/activate
```

### Step 3.3: Upgrade Package Manager & Install Dependencies

With the virtual environment active, install all pinned dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> [!NOTE]
> All package versions in `requirements.txt` are strictly pinned (e.g., `fastapi==0.141.1`, `pandas==3.0.5`, `scikit-learn==1.9.0`, `xgboost==3.4.0`) to guarantee reproducible builds without unexpected dependency drift.

---

## 4. Frontend Installation

DataInsight AI features a modern React 19 interface bundled with Vite and styled with Tailwind CSS v4.

### Step 4.1: Install Node Dependencies

Navigate into the `frontend` directory and install dependencies:

```bash
cd frontend
npm install
cd ..
```

### Step 4.2: Verify Frontend Tests & Build

Verify the frontend setup by executing the test suite and building the production bundle:

```bash
cd frontend

# Run navigation and accessibility test suite (16 tests)
npm test

# Run code linter
npm run lint

# Build production bundle
npm run build

cd ..
```

---

## 5. Configuration & Environment Setup

DataInsight AI provides safe default settings that work out-of-the-box for local development.

### Step 5.1: Create `.env` File (Optional)

Copy the provided `.env.example` to create your local `.env`:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

### Step 5.2: Configuration Parameters

| Environment Variable | Default Value | Description |
| :--- | :--- | :--- |
| `DATASET_REGISTRY_DB_PATH` | `data/registry.db` | Path to the metadata SQLite registry database. |
| `DATASET_QUALITY_DATA_DIR` | `data` | Base directory for dataset storage, caches, and stages. |
| `DISCOVERY_OFFLINE_MODE` | `0` | Set to `1` to run discovery providers in air-gapped/offline fixture mode. |
| `HUGGINGFACE_TOKEN` | *(empty)* | Optional API token to increase Hugging Face Hub rate limits. |
| `KAGGLE_USERNAME` | *(empty)* | Optional Kaggle API username. |
| `KAGGLE_KEY` | *(empty)* | Optional Kaggle API key. |
| `OPENML_API_KEY` | *(empty)* | Optional OpenML API key. |

---

## 6. Running the Application

DataInsight AI runs as a client-server architecture: FastAPI backend on port `8000` and Vite dev server on port `5173`.

### Terminal 1: Launch Backend API

From the project root with the virtual environment activated:

```powershell
# Windows PowerShell
.\venv\Scripts\Activate.ps1
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

```bash
# macOS / Linux
source venv/bin/activate
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

- API Base URL: `http://127.0.0.1:8000`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`
- Health Endpoint: `http://127.0.0.1:8000/api/health`

### Terminal 2: Launch Frontend Application

In a second terminal window:

```bash
cd frontend
npm run dev
```

- Web UI URL: `http://127.0.0.1:5173`

Open your web browser and navigate to `http://127.0.0.1:5173` to start using DataInsight AI.

---

## 7. Alternative: Legacy Streamlit Dashboard

For standalone exploratory analysis or quick single-script demonstrations, the legacy Streamlit interface is preserved:

```powershell
# In project root with venv activated:
streamlit run app.py --server.port 8501
```

Access the Streamlit dashboard at `http://127.0.0.1:8501`.

---

## 8. Common Troubleshooting & Gotchas

### Issue 1: Port `8000` or `5173` Already in Use
- **Symptom:** `Error: listen EADDRINUSE: address already in use 127.0.0.1:5173` or `[Errno 10048] error while attempting to bind on address ('127.0.0.1', 8000)`.
- **Solution:** Identify and stop the conflicting process, or specify alternative ports:
  - Backend: `uvicorn src.api:app --port 8001`
  - Frontend: `npm run dev -- --port 5174`

### Issue 2: PowerShell Execution Policy Restriction
- **Symptom:** `.\venv\Scripts\Activate.ps1 cannot be loaded because running scripts is disabled on this system`.
- **Solution:** Run the following command in PowerShell before activating:
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  ```

### Issue 3: Missing C++ Build Tools for XGBoost or SciPy on Windows
- **Symptom:** Pip fails with `Microsoft Visual C++ 14.0 or greater is required` when compiling wheels.
- **Solution:** Ensure you are using Python 64-bit and pip 24+. Pre-compiled binary wheels are available on PyPI for all pinned packages. Use `pip install --only-binary :all: xgboost scikit-learn` if needed.

### Issue 4: Node Version Mismatch in Frontend Tests
- **Symptom:** `node --test` command not found or fails.
- **Solution:** Ensure Node.js version is 18.0.0 or higher. The built-in test runner (`node --test`) was introduced in Node.js v18. Check your version with `node --version`.

---

## 9. Verification & Smoke Test

To verify that the installation is completely functional:

1. **Verify Backend Health:**
   ```bash
   curl http://127.0.0.1:8000/api/health
   ```
   *Expected response:* JSON containing `"status": "healthy"`, `"model_loaded": true`.

2. **Run Targeted Backend Tests:**
   ```bash
   pytest tests/test_dataset_download.py tests/test_dataset_workspace.py -q
   ```
   *Expected result:* All targeted tests pass.

3. **Verify Database Integrity:**
   ```bash
   python -c "import sqlite3; conn = sqlite3.connect('file:data/registry.db?mode=ro', uri=True); print(conn.cursor().execute('PRAGMA integrity_check').fetchall())"
   ```
   *Expected result:* `[('ok',)]`.
