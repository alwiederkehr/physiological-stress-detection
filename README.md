# Physiological Stress Detection Using Machine Learning and a Simulated Wearable Device

**Applied Computing in Healthcare — Thematic Seminar, Final Delivery**

An academic prototype integrating machine learning and a simulated wearable device. It classifies 30-second patterns from WESAD wrist data as `Stress` or `No Stress` (baseline). It is not a clinical diagnostic or emergency monitoring tool.

## Quick start

### 1. Train in Google Colab (once)

Open `notebooks/WESAD_Stress_Detection_Offline_ML_Pipeline.ipynb` in [Google Colab](https://colab.research.google.com/). Use a fresh CPU runtime and select **Runtime > Run all**. The notebook downloads the official WESAD ZIP (approximately 2.25 GB), reads one participant at a time from the archive, performs group-aware model selection and held-out testing, then downloads `stress_artifacts.zip`.

If the automatic download fails, obtain the original ZIP from [the authors' download page](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html) and put it at `/content/WESAD.zip` or edit the notebook's `ARCHIVE` variable to point to a trusted Drive copy. The notebook verifies the 15 synchronized subject filenames. It does not use a preprocessed Kaggle substitute. Only load trusted pickle/joblib files. A GPU is unnecessary for these scikit-learn classifiers. The total time depends on download bandwidth, Colab CPU and memory.

Extract `stress_artifacts.zip` **into the repository root**. Allow it to merge the directories. You should now have:

- `model/stress_pipeline.joblib` — fitted inference pipeline and versioned feature contract.
- `data/demo_stream.csv` — a small held-out recording for sequential replay.
- `shared/feature_extraction.py` — identical training and serving logic.
- `results/metrics.json`, `model_comparison.csv`, `per_subject.csv`, `demo_predictions.csv`, `confusion_matrix.png`, `cv_comparison.png` and `test_classification_report.txt` — actual evaluation evidence.

The model and demo stream are **not supplied as fake or pretrained artifacts** in this source package. Generate them in Colab before starting the application. No Colab connection is needed after the handoff.

### 2. Install local dependencies

Use Python 3.11 or 3.12 (64-bit). From the extracted project root, create a virtual environment and install the dependencies. The versions of NumPy, pandas, scikit-learn and joblib match the notebook.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell restricts activation, use Command Prompt with `.venv\Scripts\activate.bat`, or directly call `.venv\Scripts\python.exe -m pip install -r requirements.txt`.

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Run the local demo

Open three terminals in the project root, activating the same virtual environment in each.

**Terminal 1 — backend**

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Check `http://127.0.0.1:8000/docs` and `http://127.0.0.1:8000/health`. The model loads once at startup; a missing or incompatible export stops startup with an explanation.

**Terminal 2 — monitoring dashboard**

```bash
python -m streamlit run dashboard/app.py
```

Open `http://localhost:8501` if a browser does not open automatically. The dashboard refreshes once per second, shows received measurements, window progress, recent predictions and FHIR output. Before the first complete window, it shows a waiting state.

**Terminal 3 — simulated wearable**

```bash
python -m simulator.simulator --interval 0.2
```

The default replay interval is 0.2 wall-clock seconds per recorded second (5x replay, approximately 24–36 seconds plus HTTP overhead for 120–180 recorded seconds). Use `--interval 1` for real-time replay or `--interval 0` for a quick integration check. Source timestamps and the 30-second classification window are unchanged by replay speed. The simulator resets backend state before each run, prints predictions beside the reference labels for discussion, and exits at the end of the file. Labels are never sent to the API. Stop processes with Ctrl+C.

## Architecture

```mermaid
flowchart TD
    subgraph OFF[Google Colab - offline]
        W[Original WESAD wrist data] --> P[Align and summarize native signals at 1 Hz]
        P --> F[30-second windows and shared features]
        F --> T[Group-aware CV and held-out evaluation]
        T --> M[stress_pipeline.joblib]
        P --> D[Held-out demo_stream.csv]
    end
    subgraph ON[Local runtime]
        S[Python wearable simulator] -->|HTTP POST measurements| B[FastAPI: validate and buffer]
        B --> X[Shared feature extraction]
        X --> I[Inference with loaded model]
        I --> H[In-memory monitoring state]
        H -->|GET status and history| U[Streamlit dashboard]
        H -->|GET fhir/latest| O[FHIR R4 Observation example]
    end
    D -->|Manual file handoff| S
    M -->|Load at startup| I
```

The Colab notebook is the offline data-science environment. The local runtime processes incoming data as it arrives; online inference does not imply internet deployment. There is no database, Docker, authentication, MQTT, physical hardware or cloud deployment.

## Data and model design

The original [WESAD dataset](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) includes synchronized physiological recordings from 15 participants. This implementation uses only Empatica E4 wrist signals: BVP at 64 Hz, EDA and skin temperature at 4 Hz, and three-axis acceleration at 32 Hz. The original protocol label is sampled at 700 Hz.

Each complete recorded second contains five values: BVP mean and standard deviation, EDA mean, skin-temperature mean, and mean acceleration-vector magnitude (original units). This preserves a compact data contract. BVP variability is not heart rate; heart rate and HRV are not estimated. A second with invalid values or mixed protocol labels is removed. Baseline (original label 1) maps to No Stress (0), stress (2) maps to Stress (1); all other protocol labels are excluded. No Stress therefore denotes baseline only. Windows are 30 seconds, non-overlapping and contiguous, and training windows never mix labels. Every input channel yields four features (mean, population standard deviation, minimum, maximum), for 20 total.

A deterministic participant-level split reserves three participants for final testing. Four-fold GroupKFold on the remaining 12 compares Logistic Regression and Random Forest by macro F1. Scaling is learned within training folds. The selected model is refitted on the development participants and evaluated once on the held-out set. The notebook reports accuracy, stress precision/recall/F1, macro F1, confusion matrix and per-participant results. Test labels and participant identifiers never enter the model. The demo uses a held-out participant and up to three complete windows per condition, selected by availability rather than prediction correctness. Gaps between selected intervals remain explicit; replay omits the waiting time for those gaps.

## API and components

| Endpoint | Responsibility |
| --- | --- |
| GET /health | Confirm backend startup and model availability |
| POST /measurements | Validate and receive one second of signal summaries |
| GET /status | Current measurement, latest prediction, buffer progress and source gap count |
| GET /history | Up to 600 recent measurements and 100 predictions |
| POST /reset | Clear the single-device in-memory monitoring state |
| GET /fhir/latest | Latest experimental classification as an illustrative FHIR R4 Observation; 404 before a prediction |

Example request schema (illustrative values only):

```json
{"timestamp": 42, "bvp_mean": 0.1, "bvp_std": 12.4, "eda": 1.5, "temperature": 34.8, "acceleration": 63.9}
```

Each timestamp represents one recorded second. Duplicate or decreasing timestamps are rejected; source gaps clear incomplete windows. At 30 valid contiguous rows, the backend calls the shared feature extractor and the fitted model. The model is loaded once and never retrained by the API. A model-estimated class probability is shown when available; it is not calibrated clinical confidence. Data are held in memory and are lost when the process restarts. Run a single backend worker because this prototype uses process-local state. The dashboard only fetches status/history; it never trains or classifies. FHIR uses a text-coded R4 Observation with a simulated subject and processing timestamp, not a production terminology binding or validated clinical integration.

## Repository layout

```text
physiological-stress-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/WESAD_Stress_Detection_Offline_ML_Pipeline.ipynb
├── shared/feature_extraction.py
├── data/demo_stream.csv             # generated in Colab
├── model/stress_pipeline.joblib     # generated in Colab
├── results/                       # generated in Colab
├── simulator/simulator.py
├── backend/
│   ├── main.py
│   ├── schemas.py
│   ├── monitoring_service.py
│   ├── model_service.py
│   └── fhir_service.py
├── dashboard/app.py
├── tests/
│   ├── test_features.py
│   └── test_backend.py
└── docs/FINAL_REPORT_GUIDE.md
```

`__init__.py` files make Python packages importable. The `shared` module is embedded in the self-contained notebook and copied into the export to preserve consistency. If modifying features, update both the notebook source and contract version, retrain and regenerate artifacts. The complete WESAD archive and derived stream/model are ignored by Git by default; check the authors' terms before publishing data or derived artifacts. For assessment, provide the source and notebook and arrange permitted artifact access for the professor.

## Tests and limitations

```bash
python -m pytest -q
```

Tests use explicitly synthetic temporary fixtures to validate features, API input rejection, buffer completion, gap handling, reset, FHIR shape and simulator-to-API integration. They do not establish WESAD model performance. Run the notebook against WESAD and the local live demo to establish actual results. The dataset is small and controlled, one-second summaries lose information, baseline-only labels are limited, and simulated acquisition does not measure physical sensor reliability. Real deployment would require clinical validation, informed consent or another valid legal basis, security, data minimization, retention controls and assessment of LGPD/HIPAA where applicable. No new participant data are collected.

## References

- Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018). *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection*. ICMI 2018. https://doi.org/10.1145/3242969.3242985
- WESAD dataset: https://doi.org/10.24432/C57K5T
- Original data and usage terms: https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html (scientific, non-commercial use with attribution).
- HL7 FHIR R4 Observation: https://hl7.org/fhir/R4/observation.html
