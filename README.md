# PPE Compliance Monitoring System

A real-time computer-vision system that detects whether construction/industrial site workers are wearing required Personal Protective Equipment (helmet, vest), tracks each worker with a persistent ID across frames, flags violations that occur inside configurable danger zones, and logs everything to a searchable history with analytics and exportable reports — all through a single Streamlit dashboard.

The system consumes a **fine-tuned YOLOv8 checkpoint** (trained offline, not retrained at runtime) and wraps it with tracking, business-rule evaluation, zone geometry, debounced alerting, persistent storage, and a purpose-built UI.

---

## Features

- **Real-time PPE detection** for helmet and safety vest presence/absence using a fine-tuned YOLOv8 model.
- **Multi-source input**: local video file, RTSP stream, webcam, or uploaded video file — all processed through the identical live pipeline.
- **Persistent worker tracking** via BoT-SORT or ByteTrack (selectable), so each worker keeps a stable ID across occlusions.
- **Per-worker compliance state**: current status, missing PPE items, live non-compliance streak duration, and lifetime violation duration.
- **Configurable danger zones**: draw polygons directly in the browser; a violation is only raised when a worker is both non-compliant **and** standing inside a zone.
- **Fail-safe compliance logic**: if a required PPE item can't be confidently detected near a worker, that worker is treated as non-compliant by default rather than "unknown" — a deliberate safety-first design choice.
- **Debounced, episode-based violation logging**: one database row per continuous non-compliance episode (not one row per frame), with an annotated snapshot saved at the moment the episode opens.
- **Adjustable frame sampling**: process every frame or every Nth frame to trade accuracy for throughput on long videos — skipped frames are never sent to the detector, so this is a real performance win, not just a display throttle.
- **Live analytics dashboard**: active/compliant/non-compliant worker counts, zone violation count, and live compliance rate.
- **Historical analytics**: violations-over-time chart, most-common-missing-PPE breakdown, and aggregate compliance statistics over a selectable date range.
- **Video History**: every monitoring session (regardless of source type) is saved as an "analysis" record you can search, filter, review, or delete.
- **Video Details view**: per-analysis violation log, detection stats, timeline, captured violation screenshots, and the exact processing configuration used.
- **CSV and PDF report export** for any date range, including a per-worker breakdown.
- **Runtime-adjustable detection controls**: confidence threshold and lost-track timeout can be changed live from the sidebar while a session is running.
- **Typed, environment-driven configuration** — every tunable (model, tracker, PPE logic, zones, alerts, database, reports, sampling) is a `pydantic-settings` field overridable via `.env` or real environment variables.

---

## Demo

> 📹 **Demo video:** _[Add your Google Drive / video link here]_


---

## System Architecture

The application is a **single Python process**: Streamlit serves the UI and, in the same process, imports and drives the backend modules under `src/`. There is no separate REST/API backend — Streamlit's script-rerun model *is* the request/response cycle, and `st.cache_resource` keeps one shared `Pipeline` instance (model + tracker + database handle) alive across reruns and across every page.

- **Frontend** — `app/dashboard.py` and `app/pages/*` (Streamlit multi-page app). Contains no detection/tracking/business logic; it only renders state and forwards user actions (start/stop, source selection, zone edits, report export) into the backend.
- **Backend** — `src/*` modules: model loading and inference, tracking, PPE association rules, zone geometry, debounced alerting, and SQLite persistence. `src/pipeline.py` is the single entry point the UI (or any other caller) drives.
- **AI Pipeline** — the detector (YOLOv8) and tracker (BoT-SORT/ByteTrack) layers inside `src/`, described in detail in the [AI Pipeline](#ai-pipeline) section below.
- **Database** — an embedded **SQLite** file (`data/ppe_system.db`), accessed only through `src/database.py`. No external database server is used or required.

```mermaid
flowchart TB
    subgraph Client["User's Browser"]
        UI["Streamlit UI<br/>(rendered pages)"]
    end

    subgraph App["ppe_system — single Python process"]
        direction TB
        Dashboard["app/dashboard.py + app/pages/*<br/>presentation layer only"]
        Components["app/components/*<br/>charts, tables, sidebar, theme, zone canvas"]
        PipelineState["app/pipeline_state.py<br/>cached shared Pipeline instance"]
        Pipeline["src/pipeline.py<br/>Pipeline orchestrator"]
        Detector["src/detector.py<br/>YOLOv8 inference wrapper"]
        Tracker["src/tracker.py<br/>BoT-SORT / ByteTrack + WorkerStateManager"]
        Logic["src/ppe_logic.py<br/>PPE-to-person association & compliance rules"]
        Zones["src/zones.py<br/>polygon zones + point-in-polygon"]
        Alerts["src/alerts.py<br/>debounced violation logging + snapshots"]
        Analysis["src/analysis.py<br/>session metadata & lifecycle"]
        Settings["src/settings.py<br/>typed settings (.env driven)"]
        Reports["reports/export.py<br/>CSV / PDF generation"]
    end

    subgraph Storage["Persistent storage (local disk)"]
        DB[("SQLite<br/>data/ppe_system.db")]
        Snap[/"Snapshots<br/>data/snapshots/"/]
        ZoneFile[/"Zone polygons<br/>data/zones/zones.json"/]
        Uploads[/"Uploaded videos<br/>data/uploads/"/]
        Checkpoint[/"Model weights<br/>checkpoints/best.pt"/]
    end

    UI <--> Dashboard
    Dashboard --> Components
    Dashboard --> PipelineState --> Pipeline
    Pipeline --> Detector --> Checkpoint
    Pipeline --> Tracker
    Pipeline --> Logic
    Pipeline --> Zones --> ZoneFile
    Pipeline --> Alerts --> DB
    Alerts --> Snap
    Dashboard --> Analysis --> DB
    Analysis --> Uploads
    Dashboard --> Reports --> DB
    Settings -.configures.-> Detector
    Settings -.configures.-> Tracker
    Settings -.configures.-> Logic
    Settings -.configures.-> Alerts
    Settings -.configures.-> Zones
```

**Note on evolution from the original design:** the project's build plan (`plan.md`, kept at the repository root) originally specified a `config.yaml` and a standalone `tools/draw_zones.py` OpenCV script for zone authoring. Both were superseded during development: configuration moved to typed `pydantic-settings` (`src/settings.py`) with `.env` overrides for stronger validation and IDE support, and zone drawing moved into an embedded, browser-based **Zone Editor** page (`app/pages/3_Zone_Editor.py`) for a smoother end-to-end workflow. Neither `config.yaml` nor `tools/` exist in the current codebase.

---

## Project Structure

```
ppe_system/
├── app/                        # Streamlit presentation layer (UI only)
│   ├── dashboard.py             # Main entry point: Live Monitoring + Analytics & Reports tabs
│   ├── pipeline_state.py        # st.cache_resource-wrapped shared Pipeline singleton
│   ├── pages/                   # Additional Streamlit pages (multi-page app)
│   │   ├── 1_Video_History.py   # Search/filter/delete past analyses
│   │   ├── 2_Video_Details.py   # Per-analysis violations, stats, screenshots, config
│   │   └── 3_Zone_Editor.py     # Click-to-draw danger-zone polygon editor
│   └── components/              # Reusable, presentation-only UI building blocks
│       ├── sidebar.py            # Staged monitoring wizard (source → interval → zones → run)
│       ├── video_feed.py         # Renders the live annotated frame
│       ├── worker_table.py       # Live "currently tracked workers" table
│       ├── history_table.py      # Video History overview grid + row actions
│       ├── metrics.py            # KPI stat-tile rows
│       ├── charts.py             # Plotly charts (violations over time, PPE breakdown, timeline)
│       ├── zone_canvas.py        # Click-to-draw polygon canvas (streamlit-image-coordinates)
│       └── theme.py              # Design tokens + injected CSS for the dark "control room" theme
├── src/                         # Backend: all detection/tracking/business logic (framework-agnostic)
│   ├── settings.py               # Typed, nested, .env-driven configuration (single source of truth)
│   ├── detector.py               # Loads checkpoints/best.pt once; runs YOLOv8 inference per frame
│   ├── tracker.py                # BoT-SORT/ByteTrack wrapper + per-worker compliance/duration state
│   ├── ppe_logic.py               # Associates PPE boxes to persons; derives compliance per worker
│   ├── zones.py                   # Zone dataclass, JSON load/save, point-in-polygon, overlay drawing
│   ├── alerts.py                  # Debounced, episode-based violation logging + snapshot capture
│   ├── database.py                # SQLite schema, migrations, and all read/write access
│   ├── pipeline.py                # Orchestrates detector → tracker → logic → zones → alerts per frame
│   ├── analysis.py                # Video metadata probing, upload persistence, session lifecycle
│   └── tracker_configs/           # Ultralytics tracker YAMLs (botsort.yaml, bytetrack.yaml)
├── reports/
│   └── export.py                 # Queries the DB and renders CSV / PDF (ReportLab) summaries
├── checkpoints/
│   └── best.pt                   # Existing fine-tuned YOLOv8 checkpoint (not retrained by this app)
├── data.yaml                    # Class list/order used at training time (must match the checkpoint)
├── data/                        # Runtime-generated data (created/populated automatically)
│   ├── ppe_system.db             # SQLite database (workers, violations, analyses)
│   ├── snapshots/                # Cropped, annotated violation snapshots, grouped by analysis ID
│   ├── uploads/                  # Persisted copies of user-uploaded videos, grouped by analysis ID
│   └── zones/zones.json          # Saved danger-zone polygons
├── notebooks/                   # Reference notebooks — not part of the production pipeline
│   ├── ppe-yolo-finetuning.ipynb   # How the checkpoint in checkpoints/ was originally fine-tuned
│   └── Object_Tracking_Practical_STUDENT.ipynb  # Tracker experimentation reference
├── tests/                       # Pytest suite, one file per backend module
├── .streamlit/config.toml       # Streamlit theme + server settings
├── .env.example                 # Documents every overridable setting; copy to .env to customize
└── requirements.txt              # Python dependencies
```

A few structural decisions worth calling out:

- **`app/` never imports detection/tracking internals directly** — every page goes through `src/pipeline.py`'s `Pipeline` class or through `src/analysis.py`/`src/database.py` helpers. This keeps the UI swappable (a CLI or API frontend could reuse `src/` unchanged).
- **`src/tracker_configs/` makes the tracker backend a settings change, not a code change** — `TrackerSettings.tracker_type` picks a YAML by key (`botsort`, `bytetrack`) or accepts an arbitrary path to a custom tracker config.
- **`data/` and `reports/output/` are runtime artifacts**, not source code — they are populated as you use the app (the repository already contains sample data from prior runs/tests).
- **`notebooks/` is explicitly out of the production path** — per the project's ground rules, the shipped system loads the existing checkpoint and does not retrain; the notebooks only document how that checkpoint was produced and how tracking was prototyped.

---

## AI Pipeline

Each frame moves through the same fixed pipeline, whether it comes from a video file, an uploaded file, a webcam, or an RTSP stream:

```mermaid
flowchart TD
    A["Video Source<br/>file / webcam / RTSP / upload"] --> B["Frame Extraction<br/>cv2.VideoCapture.read() + optional frame-stride sampling"]
    B --> C["Object Detection<br/>YOLOv8 fine-tuned checkpoint (checkpoints/best.pt)<br/>classes: helmet, no_helmet, vest, no_vest, person"]
    C --> D["Tracking<br/>BoT-SORT / ByteTrack (Ultralytics model.track, persist=True)<br/>assigns a stable track_id per person"]
    D --> E["PPE Association<br/>greedy nearest-centroid matching of PPE boxes to each tracked person"]
    E --> F["Compliance Evaluation<br/>required-PPE check per person + fail-safe rule for undetected items"]
    F --> G["Zone Checking<br/>point-in-polygon test on each worker's foot/centroid point"]
    G --> H["Alerting<br/>zone violation = non-compliant AND inside a danger zone<br/>debounced, one row per continuous violation episode + snapshot"]
    H --> I[("History Storage<br/>SQLite: workers, violations, analyses")]
    I --> J["Analytics & Reports<br/>live KPIs, Plotly charts, CSV/PDF export"]
```

**Stage-by-stage detail:**

1. **Frame Extraction** (`src/pipeline.py: Pipeline.run`) — opens the source with `cv2.VideoCapture` and reads frames in a loop. A configurable `sample_interval_frames` stride (1/5/15/30, selectable in the UI) skips frames *before* they ever reach the detector, so a higher stride is a genuine processing-time reduction on long videos, not merely a slower display.
2. **Object Detection** (`src/detector.py`) — the fine-tuned YOLOv8 checkpoint is loaded exactly once (`Detector.__init__`) and reused for every frame. Confidence and IoU thresholds are configurable and the confidence threshold can be changed live from the sidebar while monitoring.
3. **Tracking** (`src/tracker.py`) — reuses the *same* loaded YOLO model (`Tracker` wraps `Detector`) and calls `model.track(..., persist=True)` instead of `model.predict(...)`, so detector and tracker never load the model twice. The tracker backend (BoT-SORT by default, or ByteTrack) is selected by config, not code. BoT-SORT's global-motion-compensation (`gmc_method`) is deliberately set to `none`: this system targets fixed CCTV-style cameras, and enabling optical-flow-based motion compensation was found (documented in `src/tracker_configs/botsort.yaml`) to *corrupt* lost-track position estimates on low-texture/occluded frames and cause spurious ID switches — turning it off measurably improved ID persistence through occlusion.
4. **PPE Association** (`src/ppe_logic.py`) — for each required item (e.g. `helmet`), a greedy nearest-neighbor match pairs every "present"/"missing" class box (`helmet`/`no_helmet`, `vest`/`no_vest`) to the closest person within a configurable distance threshold (as a fraction of the frame diagonal, so it's resolution-independent).
5. **Compliance Evaluation** (`src/ppe_logic.py`) — a worker is compliant only if every required item resolved to "present". If no PPE box is found near a person at all, the **fail-safe** setting (`fail_safe_on_missing_detection`, default `true`) treats that missing detection as non-compliant rather than "unknown" — a deliberate safety-biased default: a missed detection should not silently pass someone as safe.
6. **Zone Checking** (`src/zones.py`) — each tracked worker's reference point (foot-center or centroid, configurable) is tested against every danger-zone polygon with `cv2.pointPolygonTest`. A **zone violation** requires both conditions: inside a zone **and** non-compliant.
7. **Alerting** (`src/alerts.py`) — violations are logged as **episodes**, not per-frame events: a new database row (plus an annotated, cropped snapshot) is created the moment a worker *becomes* non-compliant; the same row's `duration` is updated every subsequent frame the worker remains non-compliant; the episode closes (allowing a fresh row next time) once the worker becomes compliant again or is no longer tracked. This avoids flooding the database with one row per frame.
8. **History Storage** (`src/database.py`) — everything lands in SQLite: `workers` (first/last seen), `violations` (per-episode records), and `analyses` (one row per monitoring session, covering all four source types uniformly).
9. **Analytics** (`app/components/charts.py`, `reports/export.py`) — the stored history feeds the live KPI row, the Analytics & Reports tab's charts, the Video Details page's per-analysis breakdown, and CSV/PDF export.

The YOLOv8 checkpoint itself was fine-tuned **offline**, outside the running application, using `notebooks/ppe-yolo-finetuning.ipynb`; the class list and order it was trained with is recorded in `data.yaml` and mirrored in `src/settings.py`'s `ModelSettings.class_names` (`helmet`, `no_helmet`, `no_vest`, `person`, `vest`). The production system **only loads and runs inference on** `checkpoints/best.pt` — it never retrains.

---

## Technologies Used

| Category | Technology | Role in this project |
|---|---|---|
| **Frontend** | [Streamlit](https://streamlit.io/) | Multi-page web UI, session state, live-updating fragments |
| | [streamlit-image-coordinates](https://pypi.org/project/streamlit-image-coordinates/) | Click-to-place polygon vertices in the embedded Zone Editor |
| | Plotly (via `plotly`) | Interactive analytics charts rendered inside Streamlit |
| **Backend / Core** | Python 3 (`dataclasses`, `pathlib`, `uuid`) | Core application logic in `src/` |
| | [Pydantic](https://docs.pydantic.dev/) / [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) | Typed, validated, `.env`-driven configuration |
| | [OpenCV](https://opencv.org/) (`opencv-python`) | Video I/O, drawing overlays, polygon/point-in-polygon geometry, snapshot cropping |
| **AI / Detection** | [Ultralytics YOLOv8](https://docs.ultralytics.com/) | Object detection backbone; loads the fine-tuned `checkpoints/best.pt` |
| | PyTorch (transitive dependency of `ultralytics`) | Tensor/inference runtime beneath YOLOv8 |
| **Tracking** | BoT-SORT (default) / ByteTrack | Multi-object tracking with persistent IDs, via `ultralytics`' built-in `model.track()` |
| | `lap` | Linear assignment solver used by the tracker's association step |
| **Database** | SQLite (Python's built-in `sqlite3`) | Embedded, file-based persistence — no external DB server |
| **Visualization** | Plotly, OpenCV drawing primitives | Charts, bounding boxes, zone overlays, KPI tiles |
| **Reporting** | [pandas](https://pandas.pydata.org/) | Tabular aggregation for CSV export and per-worker breakdowns |
| | [ReportLab](https://www.reportlab.com/) | Generates the PDF compliance summary report |
| **Deployment** | *Not specified in the repository* | No Dockerfile, container config, or CI/CD pipeline is present — see [Installation](#installation) for running it directly with Python |
| **Utilities** | `uuid` | Unique analysis IDs |
| | `functools.lru_cache` / `st.cache_resource` | Singleton settings object and singleton Pipeline (model/tracker/DB) across reruns |

---

## Installation

> These steps assume Windows with PowerShell, matching the development environment for this repository; the equivalent Bash commands are noted where they differ.

**1. Clone the repository**

```bash
git clone <your-repository-url>
cd ppe_system
```

**2. Create and activate a virtual environment**

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> `ultralytics` pulls in PyTorch automatically. If you have an NVIDIA GPU and want CUDA-accelerated inference, install the CUDA-matched PyTorch build **before** installing `requirements.txt` (see the [official PyTorch install matrix](https://pytorch.org/get-started/locally/)) — otherwise pip will install the CPU-only wheel by default.

**4. Download the model weights**

The fine-tuned YOLOv8 checkpoint is not stored in this repository (or is stored via Git LFS/an external drive — confirm which applies to your clone). Download it and place it at `checkpoints/best.pt`:

> 📦 **Model weights:** _[Add your Google Drive checkpoint link here]_

```bash
# after downloading, ensure the file lives at:
ppe_system/checkpoints/best.pt
```

**5. Configure environment variables**

```bash
cp .env.example .env      # macOS/Linux
copy .env.example .env    # Windows PowerShell
```

Edit `.env` to override any defaults (device, thresholds, tracker type, paths, etc.) — see [`.env.example`](.env.example) for the full list of settings and the [Requirements](#requirements) section below for guidance on `PPE_MODEL__DEVICE`.

**6. Run the application**

This project has no separate backend server process — Streamlit runs the UI and the backend pipeline together in one process:

```bash
streamlit run app/dashboard.py
```

Streamlit will print a local URL (typically `http://localhost:8501`); open it in your browser. There is no separate "run frontend" step — the command above starts both.

---

## Requirements

| Requirement | Details |
|---|---|
| **Python version** | Not explicitly pinned anywhere in the repository (no `pyproject.toml`, `setup.py`, or `.python-version` file exists). The codebase uses modern union type hints (e.g. `str \| None`) throughout `src/`, which **require Python 3.10 or newer**. Python 3.10–3.12 is recommended. |
| **CUDA version** | Not specified in the repository. `PPE_MODEL__DEVICE` in `.env` accepts `cpu`, `cuda`, or `cuda:0` (default: `cuda`). If using GPU inference, install a PyTorch build matching your installed CUDA driver version before installing `requirements.txt` (see [Installation](#installation), step 3). |
| **GPU** | Not required — `device` can be set to `cpu`. Not explicitly specified by the repository, but real-time video inference with YOLOv8 is substantially faster on a CUDA-capable NVIDIA GPU; CPU-only inference is usable for testing on shorter clips or lower frame-sampling rates. |
| **RAM** | Not specified in the repository. As general guidance for running a YOLOv8 model plus Streamlit and OpenCV video decoding: 8 GB minimum, 16 GB recommended, especially when processing high-resolution video or running multiple browser tabs against the dashboard. |
| **Disk space** | The checkpoint (`checkpoints/best.pt`) is ~22 MB. Beyond that, `data/uploads/`, `data/snapshots/`, and `reports/output/` grow over time as you monitor sources and export reports — plan for a few GB of headroom if you process many/long videos. |

---

## Running the Application

Start the dashboard from the `ppe_system/` directory:

```bash
streamlit run app/dashboard.py
```

### Live Monitoring (the "Live Monitoring" tab)

The sidebar walks you through a fixed staged workflow, identical for every source type:

1. **Choose a source**, in the sidebar under **Source**:
   - **Webcam** — enter a webcam device index (`0` for the default camera).
   - **Local Path / RTSP** — enter a local video file path (e.g. `C:\videos\clip.mp4`) or an `rtsp://` stream URL.
   - **Upload Video** — upload an `.mp4`/`.avi`/`.mov`/`.mkv` file; it is persisted under `data/uploads/<analysis-id>/`.
2. **Pick a sampling interval** (Every frame / Every 5 / 15 / 30 frames) — higher values process fewer frames for faster throughput on long videos.
3. Click **Continue**. You'll be prompted to **create or edit detection zones** for this source (see [Create Zones](#create-zones) below), or skip.
4. Click **Start Monitoring**. The live annotated feed, KPI row, and tracked-worker table begin updating in real time; adjust the **confidence threshold** and **lost-track timeout** sliders at any time — changes apply immediately, mid-session.
5. Click **Stop** at any time, or let the source play out to completion. Either way, the session is finalized and saved to **Video History**.

### Create Zones

Danger zones can be authored two ways:
- **Inline**, right after selecting a source (the prompt offers "Yes, edit zones", which opens the **Zone Editor** pre-loaded with a frame grabbed from the source you just chose).
- **Standalone**, via the **Zone Editor** page in the sidebar navigation at any time — choose a reference frame from a previous analysis or upload a reference image, click to place polygon vertices, name and save the zone. Existing zones can be removed individually from either the Zone Editor page or the Live Monitoring sidebar.

### Monitor

While a session is running, the **Live Monitoring** tab shows:
- A live annotated video frame (bounding boxes colored by status: green = compliant, red = non-compliant, orange = zone violation).
- A KPI row: active workers, compliant, non-compliant, zone violations, and overall compliance rate.
- A live **Tracked Workers** table with each worker's status, missing PPE, current zone, zone-violation flag, and violation streak duration.

### View History

Open the **Video History** page to search by filename, filter by status (Pending/Processing/Completed/Failed), and view or delete any past analysis (deleting also removes its stored video and snapshots from disk).

### View Analytics

Switch to the **Analytics & Reports** tab on the main dashboard to see aggregate statistics (monitored workers, workers with violations, compliance rate, total violation time) over a selectable date range, plus violations-over-time and missing-PPE-breakdown charts, with **Export CSV** / **Export PDF Summary** buttons. For a single session's detail, open **Video Details** from Video History's "View" action.

---

## User Workflow

```mermaid
flowchart TD
    Start(["Open the dashboard<br/>streamlit run app/dashboard.py"]) --> Source["Select a source<br/>Local Path / RTSP / Webcam / Upload Video"]
    Source --> Interval["Choose a sampling interval"]
    Interval --> Continue["Click Continue"]
    Continue --> ZonePrompt{"Create or edit<br/>danger zones?"}
    ZonePrompt -->|"Yes"| ZoneEditor["Zone Editor page<br/>click to draw polygons, name & save"]
    ZonePrompt -->|"Skip"| Ready
    ZoneEditor --> Ready["Ready stage<br/>(Start Monitoring enabled)"]
    Ready --> StartBtn["Click Start Monitoring"]
    StartBtn --> Live["Live frame loop<br/>detect → track → evaluate compliance → check zones → alert"]
    Live --> Adjust["Adjust confidence /<br/>lost-track timeout live (optional)"]
    Adjust --> Live
    Live --> StopCond{"User clicks Stop,<br/>or source ends?"}
    StopCond -->|"No"| Live
    StopCond -->|"Yes"| Finalize["Session finalized<br/>saved as an analysis record"]
    Finalize --> History["Video History page<br/>search / filter / delete"]
    History --> Details["Video Details page<br/>violations, stats, screenshots, config"]
    Finalize --> Analytics["Analytics & Reports tab<br/>date-range charts + CSV/PDF export"]
```

---

## Dashboard Overview

| Section | Where | What it shows |
|---|---|---|
| **Source** | Sidebar, "Source" | Staged wizard for picking a source (Local Path/RTSP, Webcam, Upload Video) and a frame-sampling interval, before advancing to zone setup and monitoring. |
| **Controls** | Sidebar, "Controls" | **Start Monitoring** / **Stop** buttons; enabled/disabled based on workflow stage so you can't start twice or stop a session that isn't running. |
| **Detection** | Sidebar, "Detection" | Live confidence-threshold slider and a read-only summary of which PPE items are currently required for compliance. |
| **Tracking** | Sidebar, "Tracking" | Live **Lost Track Timeout** slider — how many consecutive frames a temporarily occluded/lost worker keeps their ID and history before being dropped. |
| **Zones** | Sidebar, "Zones" | Lists currently loaded danger zones with per-zone removal, plus a "Reload Zones" button to re-read `data/zones/zones.json` from disk (e.g. after editing it elsewhere). |
| **Live feed & KPIs** | Main panel, "Live Monitoring" tab | The annotated video frame, a KPI row (active/compliant/non-compliant workers, zone violations, compliance rate), and the live tracked-workers table, refreshed roughly 30× per second while a session runs. |
| **Workers** | Main panel, "Live Monitoring" tab (right column) | Live table: worker ID, compliance status, missing PPE items, current zone, zone-violation flag, and ongoing violation-streak duration. |
| **Analytics** | Main panel, "Analytics & Reports" tab | Date-range selector (24h/7d/30d/all-time), summary KPI tiles, a violations-over-time bar chart, and a most-common-missing-PPE horizontal bar chart, all computed from SQLite history. |
| **Reports** | Main panel, "Analytics & Reports" tab, "Export" | **Export CSV** and **Export PDF Summary** buttons; the PDF includes overall statistics plus a per-worker violation breakdown, generated with ReportLab. |
| **History** | "Video History" page | Searchable/filterable table of every past analysis (any source type), with per-row **View** (opens Video Details) and **Delete** (with confirmation; removes DB rows, stored video, and snapshots). |
| **Video Details** | "Video Details" page | For a single selected analysis: summary KPI tiles, a violations table, detection-stats/timeline charts, a screenshot gallery of captured violations, and a metadata/config tab showing the exact settings used for that run. |
| **Zone Editor** | "Zone Editor" page | Click-to-draw polygon editor: choose a reference frame (from a previous analysis or an uploaded image), click to add vertices, undo/clear/finish, name and save zones, or discard changes and reload from disk. |

---

## Notes on Missing / Unconfirmed Information

To keep this document accurate rather than speculative, the following are **not present in the repository** and should be confirmed or added by the maintainer:

- No `LICENSE` file — the project's license terms are undefined.
- No Dockerfile, `docker-compose.yml`, or other container/deployment configuration.
- No CI/CD pipeline configuration (e.g. GitHub Actions).
- No pinned Python version (`pyproject.toml`, `.python-version`); this document infers **Python 3.10+** from the `X | None` type-hint syntax used throughout `src/`.
- No explicit GPU/CUDA/RAM requirements are documented in the codebase; figures above are general guidance, not values taken from the repo.
- The model weights (`checkpoints/best.pt`) and any demo video/screenshots are expected to be distributed externally (e.g. Google Drive) — links are left as placeholders above for the maintainer to fill in.
