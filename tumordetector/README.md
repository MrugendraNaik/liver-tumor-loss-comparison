# TumorDetector

A clinician-facing workstation for liver and tumour segmentation in abdominal CT.
A doctor fills in the patient details, drops in a CT volume, and gets back a
segmentation, quantitative measurements (liver and tumour volume, tumour burden,
lesion table) and a printable PDF report.

It runs the five models from our paper
**"Assessing Loss Functions for Multiclass Liver and Tumor Segmentation Using 3D U-Net"**
(Mrugendra Naik, Yashika Dhawral, Anushka Unde, Suja Jayachandran; under review):
a residual 3D U-Net trained with the Focal Tversky loss under five-fold
cross-validation on the 131 LiTS volumes. Training code, per-case results and the
external validation are in the [main folder of this repository](../README.md);
this folder (`tumordetector/`) contains the web application.

> **Research and decision support only. Not a diagnostic device.** Every
> measurement comes from an algorithmic segmentation and must be verified by a
> qualified radiologist.

## The model

| | |
|---|---|
| Network | MONAI `UNet`, 3D, channels 16-32-64-128-256, strides 2, 2 residual units, instance norm, 4.8 M parameters |
| Training | Focal Tversky loss (alpha 0.3, beta 0.7, gamma 0.75), 200 epochs, five-fold cross-validation on LiTS, last-epoch models |
| Preprocessing | RAS orientation, 1.5 x 1.5 x 1.0 mm, HU window [-200, 200] scaled to [0, 1], crop to the body |
| Inference | 160 x 160 x 96 sliding window, overlap 0.5, Gaussian blending; softmax averaged over the five folds; probabilities interpolated back to the native grid; largest connected liver + tumour component kept |
| Cross-validation (LiTS) | tumour DSC 0.5637 +/- 0.0621, liver DSC 0.9104 +/- 0.0349 (mean +/- SD of fold means) |
| External test (184 scans, TCIA Colorectal-Liver-Metastases) | per-case DSC 0.949 for liver including tumour, 0.613 for tumour |

For each scan the app also reports the **agreement between the five folds** (mean
pairwise DSC) as an uncertainty signal: where five independently trained networks
draw the same boundary, the boundary is stable.

## Quick start

Already set up? From the `tumordetector` folder in PowerShell:

```powershell
.\run.ps1
```

Then open **<http://127.0.0.1:8077>**. Press `Ctrl+C` in that window to stop.

## Setup

All commands are run from the `tumordetector` folder in PowerShell:

```powershell
cd liver-tumor-loss-comparison\tumordetector
```

### Prerequisites

| Tool | Version used | Check with |
|---|---|---|
| Python | 3.10 | `python --version` |
| Node.js | 22.x | `node --version` |
| npm | 10+ | `npm --version` |
| NVIDIA GPU + driver (optional) | CUDA 12.x | `nvidia-smi` |

A GPU is optional: the service falls back to the CPU automatically, but a scan
then takes minutes instead of seconds.

### 1. Backend

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line must print `2.6.0+cu124 True` on a GPU machine. Install torch
**first**, from the CUDA index: MONAI declares torch as a dependency, and
installing it the other way round silently replaces the CUDA build with the
CPU-only one.

### 2. Models

The weights are not stored in the repository. Either:

- **download** `fold_1.pth` ... `fold_5.pth` from the
  [Releases](https://github.com/MrugendraNaik/liver-tumor-loss-comparison/releases) page into the `models\` folder, or
- **export them** from your own training run (`train.py` in the main folder):

  ```powershell
  .\.venv\Scripts\python.exe backend\tools\export_models.py --results D:\LIVERLAST\lits_v2_results
  ```

  This writes the network weights (without the optimizer state, about 19 MB
  per fold) and refreshes `models\model_card.json` with the cross-validation
  scores and learning curves shown under "Model performance".

Then check that all five load:

```powershell
.\.venv\Scripts\python.exe backend\tools\verify_pipeline.py
```

With `--image <scan> --label <reference>` the same script runs the whole pipeline
on one scan and prints its DSC, for example to compare a TCIA scan with its row
in `../results/external/scores_per_case.csv`. Verified on external case 1113:
the app gives tumour DSC 0.9269 against 0.9261 from the paper's pipeline, and
liver-including-tumour DSC 0.9686 for both.

### 3. Frontend

```powershell
cd frontend
npm install
npm run build
cd ..
```

`npm run build` type-checks and bundles the UI into `frontend\dist\`, which the
backend serves.

## How it fits together

`npm run build` compiles the React app once into `frontend\dist\`. On startup the
backend checks for that folder and, if present, serves it. So a single uvicorn
process answers everything:

```
one process, one port  ->  http://127.0.0.1:8077
   /            the web interface   (from frontend\dist\)
   /assets/*    its JS and CSS bundles
   /api/*       health, model, studies, slices, PDF, mask
```

That means:

- **To use the app, you start one thing: the backend.** Then open the port in a
  browser.
- **You do not run `npm` to use the app.** You run it once at setup to produce
  `dist\`, and again only after you edit UI source.
- If `frontend\dist\` is missing, `/api/*` still works but `/` returns 404 —
  the browser gets nothing to display.

## Running it

```powershell
.\run.ps1
```

Open **<http://127.0.0.1:8077>**. Stop with `Ctrl+C`.

The window stays open and appears to hang — that is normal, it is the server
waiting for requests. Leave it open while you use the app; every click logs a
line there, which doubles as the debug view. A healthy start looks like:

```
INFO:  Loading fold checkpoints...
INFO:  Loaded fold_1 from ...\models\fold_1.pth
       ... folds 2-5 ...
INFO:  Ready on NVIDIA GeForce RTX ... with 5 folds
INFO:  Uvicorn running on http://127.0.0.1:8077 (Press CTRL+C to quit)
```

The five checkpoints load once at startup, not per scan — so each
analysis only runs the networks.

### Starting the backend without the script

`run.ps1` is only a wrapper. The backend itself is one command — note the `cd`,
because `app.main:app` is an import path resolved from the current folder:

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8077
```

| Piece | Meaning |
|---|---|
| `..\.venv\Scripts\python.exe` | the project's Python, the one with torch + MONAI |
| `-m uvicorn` | run the uvicorn ASGI server |
| `app.main:app` | serve the `app` object in `backend\app\main.py` |
| `--port 8077` | the port to listen on |

If PowerShell refuses to run `run.ps1` ("running scripts is disabled"), either
allow local scripts once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

or just use the two-line form above, which needs no policy change.

### Editing the UI (optional)

Only if you are changing `frontend\src\`. This adds a *second* server with hot
reload; the backend must still be running in its own window.

```powershell
.\run.ps1 -Dev            # starts both, UI at http://localhost:5173
```

or, by hand, in a second terminal:

```powershell
cd frontend
npm run dev               # http://localhost:5173, proxies /api to :8077
```

Use **:5173** while developing. When finished, run `npm run build` so the
production bundle on :8077 picks up your changes.

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `torch.cuda.is_available()` is `False` | The CPU wheel got installed. Re-run backend step (b). |
| Startup raises `RuntimeError: No fold checkpoints could be loaded` | `models\fold_1.pth` ... `fold_5.pth` are missing. See [Models](#models). |
| Startup raises a `load_state_dict` size-mismatch | `UNET_KWARGS` in `backend\app\config.py` no longer matches the checkpoints. The strict load is deliberate — it fails loudly rather than segmenting with random weights. |
| `/` returns 404 but `/api/health` works | The UI was never built. Run `npm run build` in `frontend\` (setup step 2). |
| Port 8077 already in use | Another instance is still running. Close that window, or start this one with `--port 8078`. |
| Upload rejected with 415 | Only `.nii` and `.nii.gz` are accepted. |
| The terminal looks frozen after "Uvicorn running" | That is the server idling, waiting for requests. Leave it open and use the browser. |
| `npm run dev` page loads but every request fails | The backend is not running. `npm run dev` only serves the UI — start the backend in a second window. |
| PowerShell: "running scripts is disabled on this system" | Execution policy blocks `run.ps1`. Use the two-line uvicorn command, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. |
| `ModuleNotFoundError: No module named 'app'` | You are in the wrong folder. `cd backend` before the uvicorn command. |
| UI edits do not show at :8077 | The production bundle is stale. Re-run `npm run build`, or develop against :5173. |

## Using it: your first scan

With the server running, open <http://127.0.0.1:8077>.

1. **Click "New study"** in the left rail.
2. **Fill in the patient details.** All fields are optional; they populate the
   report header.
3. **Attach the CT volume**: drag it onto the drop zone or click to browse.
   Only `.nii` and `.nii.gz` are accepted, up to 1 GiB. Any abdominal CT works,
   for example a volume from LiTS or a scan of the TCIA Colorectal-Liver-Metastases
   collection converted to NIfTI.
4. **Click "Run analysis."** The view switches to the study and shows live
   progress through each fold. It takes seconds on a GPU and minutes on a CPU.
5. **Read the result.** Total liver volume, tumour volume, tumour burden % and
   lesion count sit across the top; the lesion table is below the viewer.
6. **Scroll the images** with the mouse wheel, or arrow keys (PageUp/PageDown
   jumps ten). The strip under the image marks which slices contain liver
   (blue) and tumour (red). Click a lesion chip to jump straight to it.
   Adjust overlay opacity top-right, or toggle it off to see the raw CT.
7. **Click "PDF report"** for the printable report, or **"Mask"** to download
   the segmentation as NIfTI for ITK-SNAP or 3D Slicer.
8. **Click "Model performance"** in the left rail for the cross-validation
   results of the five models and their learning curves.

Studies persist in `data\studies\` and reappear in the worklist after a
restart. Delete one with the trash icon on its page.

## Layout

```
backend/
  app/
    config.py       model, preprocessing and inference settings
    model.py        checkpoint loading, the fold ensemble
    inference.py    preprocessing, ensemble, geometry restoration, post-processing
    analysis.py     volumes, tumour burden, lesion inventory
    rendering.py    slice PNGs for the viewer and report
    report.py       PDF generation
    store.py        study persistence
    main.py         HTTP API
  tools/
    export_models.py     copies the paper's weights and results into models/
    verify_pipeline.py   checks the models load and scores one scan
frontend/
  src/
    api.ts                typed client
    App.tsx               shell, worklist, polling
    views/Intake.tsx      patient form + upload
    views/StudyView.tsx   findings, lesions, provenance
    views/ModelPanel.tsx  cross-validation results and learning curves
    components/Viewer.tsx axial viewer
models/
  model_card.json         cross-validation scores and learning curves
  fold_1.pth ... fold_5.pth   weights (from the Release, not in git)
data/studies/<id>/        uploads and results (gitignored - patient data)
```

## API

| Route | Purpose |
|---|---|
| `POST /api/studies` | multipart upload + patient fields, returns the study |
| `GET /api/studies` | worklist |
| `GET /api/studies/{id}` | status, progress, findings |
| `DELETE /api/studies/{id}` | remove a study and its stored volume |
| `GET /api/studies/{id}/slice/{i}/image.png?wc&ww` | windowed CT slice |
| `GET /api/studies/{id}/slice/{i}/mask.png` | transparent overlay |
| `GET /api/studies/{id}/report.pdf` | the report |
| `GET /api/studies/{id}/mask.nii.gz` | label map for ITK-SNAP / 3D Slicer |
| `GET /api/model`, `GET /api/model/curves` | architecture, CV scores, learning curves |

## Notes

- **Pre-normalised input is detected.** A volume already in the [0, 1] model
  space is not windowed a second time; the display copy is mapped back onto a
  Hounsfield-like scale and both facts are flagged as warnings on the study.
- **Measurements use the original voxel spacing**, because the mask is resampled
  back onto the source grid rather than measured on the model's grid.
- **Lesion long axis** is the longest in-plane chord on the widest axial
  cross-section (RECIST convention), computed over the convex hull.
- Anatomical locations are coarse (lobe / superior-inferior / anterior-posterior).
  True Couinaud segments are not recoverable from a binary mask.

## License

MIT, see [LICENSE](LICENSE).
