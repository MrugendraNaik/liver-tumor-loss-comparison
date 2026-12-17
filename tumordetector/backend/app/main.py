"""HTTP surface for the liver/tumour segmentation workstation."""

from __future__ import annotations

import gzip
import logging
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import nibabel as nib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import analysis, config, inference, rendering, report
from .model import FoldEnsemble
from .store import STATUS_COMPLETE, STATUS_FAILED, STATUS_RUNNING, StudyStore

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(name)s  %(message)s"
)
logger = logging.getLogger("tumordetector")

# One worker: inference is GPU-bound and already serialised by the ensemble
# lock, so a deeper pool would only queue work in a less visible place.
EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    config.STUDIES_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Loading fold checkpoints...")
    STATE["ensemble"] = FoldEnsemble()
    STATE["store"] = StudyStore()
    description = STATE["ensemble"].describe()
    logger.info(
        "Ready on %s with %d folds", description["device_name"], len(description["folds"])
    )
    yield
    EXECUTOR.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="TumorDetector", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    # The Vite dev server runs on a different port; in production the built
    # frontend is served from this same app and no cross-origin call happens.
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def ensemble() -> FoldEnsemble:
    return STATE["ensemble"]


def store() -> StudyStore:
    return STATE["store"]


def _require_study(study_id: str):
    study = store().get(study_id)
    if study is None:
        raise HTTPException(status_code=404, detail="Study not found")
    return study


def _require_arrays(study_id: str) -> tuple[np.ndarray, np.ndarray]:
    arrays = store().arrays(study_id)
    if arrays is None:
        raise HTTPException(status_code=409, detail="This study has no analysis result yet")
    return arrays


# --------------------------------------------------------------------------
# Model metadata
# --------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "folds": len(ensemble().folds), "device": str(ensemble().device)}


def _cv_summary() -> dict:
    """Cross-validated scores of the paper (mean +- SD of the five fold means)."""
    card = ensemble().card.get("cross_validation") or {}
    tumor, liver = card.get("tumor_dsc") or {}, card.get("liver_dsc") or {}
    return {"tumor_mean": tumor.get("mean"), "tumor_sd": tumor.get("sd"),
            "liver_mean": liver.get("mean"), "liver_sd": liver.get("sd")}


@app.get("/api/model")
def model_info() -> dict:
    description = ensemble().describe()
    summary = _cv_summary()
    scored = [fold for fold in description["folds"] if fold["mean_dice"] is not None]
    description["cross_validation"] = {
        "folds": len(description["folds"]),
        "mean_dice": summary["tumor_mean"],
        "std_dice": summary["tumor_sd"],
        "liver_mean_dice": summary["liver_mean"],
        "liver_std_dice": summary["liver_sd"],
        "best_fold": max(scored, key=lambda f: f["mean_dice"])["name"] if scored else None,
        "metric": ensemble().card.get("metric"),
    }
    description["preprocessing"] = {
        "target_spacing_mm": list(config.TARGET_SPACING),
        "hu_window": [config.HU_MIN, config.HU_MAX],
        "inference_mode": config.INFERENCE_MODE,
        "roi_size": list(config.SW_ROI_SIZE),
        "overlap": config.SW_OVERLAP,
    }
    description["window_presets"] = config.WINDOW_PRESETS
    description["classes"] = [
        {"value": value, "label": label, "color": config.CLASS_COLORS.get(value)}
        for value, label in config.CLASS_LABELS.items()
    ]
    return description


@app.get("/api/model/curves")
def training_curves() -> dict:
    """Per-fold learning curves from the model card.

    Training loss is logged every epoch; validation DSC every 10 epochs (it was
    used only to draw these curves, never to pick a checkpoint).
    """
    series = {
        "loss_train": "Training loss",
        "dice_val_liver": "Validation DSC (liver)",
        "dice_val_tumor": "Validation DSC (tumour)",
    }
    folds = []
    for name in config.FOLD_NAMES:
        history = ((ensemble().card.get("folds") or {}).get(name) or {}).get("history")
        if not history:
            continue
        epochs = len(history.get("train_loss", []))
        entry: dict = {"fold": name, "epochs": epochs, "series": {"loss_train": history.get("train_loss", [])}}
        for key, source in (("dice_val_liver", "val_liver"), ("dice_val_tumor", "val_tumor")):
            values: list = [None] * epochs
            for epoch, value in zip(history.get("val_epoch", []), history.get(source, [])):
                if 1 <= epoch <= epochs:
                    values[epoch - 1] = value
            entry["series"][key] = values
        folds.append(entry)
    return {"labels": series, "folds": folds}


# --------------------------------------------------------------------------
# Studies
# --------------------------------------------------------------------------


def _process(study_id: str) -> None:
    """Background worker: run the model and record the results."""
    current = store()

    def progress(stage: str, fraction: float) -> None:
        current.update(study_id, stage=stage, progress=round(float(fraction), 3))

    try:
        current.update(study_id, status=STATUS_RUNNING, stage="Starting", progress=0.01)
        upload = current.upload_path(study_id)
        result = inference.run_inference(upload, ensemble(), progress)

        progress("Measuring lesions", 0.96)
        findings = analysis.analyse(result.prediction, result.spacing_mm)

        progress("Saving results", 0.98)
        current.save_arrays(study_id, result.volume_hu, result.prediction)

        description = ensemble().describe()
        summary = _cv_summary()
        current.update(
            study_id,
            status=STATUS_COMPLETE,
            stage="Complete",
            progress=1.0,
            error=None,
            shape=list(result.original_shape),
            spacing_mm=[round(float(s), 4) for s in result.spacing_mm],
            slice_count=int(result.prediction.shape[2]),
            findings=findings.to_dict(),
            warnings=result.warnings,
            model_info={
                "architecture": "Residual 3D U-Net (MONAI), 16-256 channels, Focal Tversky loss",
                "folds_used": result.folds_used,
                "fold_agreement": result.fold_agreement,
                "mean_confidence": result.mean_confidence,
                "per_fold": result.fold_predictions,
                "device_name": description["device_name"],
                "duration_s": result.duration_s,
                "inference_mode": result.inference_mode,
                "intensity_range": [round(v, 2) for v in result.intensity_range],
                "kfold_summary": (
                    f"5-fold CV on LiTS: tumour DSC {summary['tumor_mean']:.4f} +/- "
                    f"{summary['tumor_sd']:.4f}, liver DSC {summary['liver_mean']:.4f} +/- "
                    f"{summary['liver_sd']:.4f}"
                    if summary["tumor_mean"] is not None and summary["liver_mean"] is not None
                    else "-"
                ),
            },
        )
        logger.info("Study %s complete in %.1fs", study_id, result.duration_s)
    except Exception as exc:  # noqa: BLE001 - surfaced to the operator
        logger.exception("Study %s failed", study_id)
        current.update(
            study_id,
            status=STATUS_FAILED,
            stage="Failed",
            progress=1.0,
            error=f"{type(exc).__name__}: {exc}",
            model_info={"traceback": traceback.format_exc(limit=6)},
        )


@app.post("/api/studies", status_code=202)
async def submit_study(
    file: UploadFile = File(...),
    patient_id: str = Form(""),
    patient_name: str = Form(""),
    patient_sex: str = Form(""),
    patient_age: str = Form(""),
    accession: str = Form(""),
    referring_physician: str = Form(""),
    clinical_notes: str = Form(""),
    study_description: str = Form(""),
) -> JSONResponse:
    filename = file.filename or "upload.nii.gz"
    if not filename.lower().endswith(config.ALLOWED_SUFFIXES):
        raise HTTPException(
            status_code=415,
            detail="Only NIfTI volumes are accepted (.nii or .nii.gz).",
        )

    study = store().create(
        patient_id=patient_id.strip(),
        patient_name=patient_name.strip(),
        patient_sex=patient_sex.strip(),
        patient_age=patient_age.strip(),
        accession=accession.strip(),
        referring_physician=referring_physician.strip(),
        clinical_notes=clinical_notes.strip(),
        study_description=study_description.strip(),
        source_filename=filename,
    )

    destination = store().upload_path(study.study_id)
    written = 0
    try:
        chunk = await file.read(4 * 1024 * 1024)
        # The upload is always stored as upload.nii.gz. An uncompressed .nii is
        # gzipped on the way in, otherwise nibabel rejects it as "not a gzip file".
        already_gzipped = chunk[:2] == b"\x1f\x8b"
        opener = destination.open("wb") if already_gzipped else gzip.open(destination, "wb", compresslevel=1)
        with opener as handle:
            while chunk:
                written += len(chunk)
                if written > config.MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Upload exceeds the 1 GiB limit.")
                handle.write(chunk)
                chunk = await file.read(4 * 1024 * 1024)
    except HTTPException:
        store().delete(study.study_id)
        raise
    except Exception as exc:  # noqa: BLE001
        store().delete(study.study_id)
        raise HTTPException(status_code=400, detail=f"Could not store upload: {exc}") from exc
    finally:
        await file.close()

    if written == 0:
        store().delete(study.study_id)
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    store().update(study.study_id, source_bytes=written)
    EXECUTOR.submit(_process, study.study_id)
    return JSONResponse(status_code=202, content=store().get(study.study_id).to_dict())


@app.get("/api/studies")
def list_studies() -> list[dict]:
    return [study.to_dict() for study in store().list()]


@app.get("/api/studies/{study_id}")
def get_study(study_id: str) -> dict:
    return _require_study(study_id).to_dict()


@app.delete("/api/studies/{study_id}", status_code=204)
def delete_study(study_id: str) -> Response:
    if not store().delete(study_id):
        raise HTTPException(status_code=404, detail="Study not found")
    return Response(status_code=204)


# --------------------------------------------------------------------------
# Imaging
# --------------------------------------------------------------------------

_CACHEABLE = {"Cache-Control": "public, max-age=86400"}


@app.get("/api/studies/{study_id}/slice/{index}/image.png")
def slice_image(study_id: str, index: int, wc: float = 50.0, ww: float = 400.0) -> Response:
    _require_study(study_id)
    volume, _ = _require_arrays(study_id)
    png = rendering.render_ct_slice(volume, index, wc, ww)
    return Response(content=png, media_type="image/png", headers=_CACHEABLE)


@app.get("/api/studies/{study_id}/slice/{index}/mask.png")
def slice_mask(study_id: str, index: int, outline: bool = False) -> Response:
    _require_study(study_id)
    _, prediction = _require_arrays(study_id)
    png = rendering.render_mask_slice(prediction, index, outline=outline)
    return Response(content=png, media_type="image/png", headers=_CACHEABLE)


@app.get("/api/studies/{study_id}/report.pdf")
def study_report(study_id: str) -> Response:
    study = _require_study(study_id)
    if study.status != STATUS_COMPLETE:
        raise HTTPException(status_code=409, detail="The analysis is not finished yet")
    volume, prediction = _require_arrays(study_id)
    pdf = report.build_report(study.to_dict(), volume, prediction)
    label = (study.patient_id or study.study_id).replace(" ", "_")
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="report_{label}.pdf"'},
    )


@app.get("/api/studies/{study_id}/mask.nii.gz")
def download_mask(study_id: str) -> Response:
    """The raw label map, so the segmentation opens in ITK-SNAP or 3D Slicer."""
    study = _require_study(study_id)
    if study.status != STATUS_COMPLETE:
        raise HTTPException(status_code=409, detail="The analysis is not finished yet")
    _, prediction = _require_arrays(study_id)

    spacing = study.spacing_mm or [1.0, 1.0, 1.0]
    affine = np.diag([*spacing, 1.0])
    image = nib.Nifti1Image(np.asarray(prediction), affine)
    # nibabel only gzips when it can see a .nii.gz filename, so an in-memory
    # write produces a bare .nii that has to be compressed explicitly.
    return Response(
        content=gzip.compress(image.to_bytes()),
        media_type="application/gzip",
        headers={"Content-Disposition": f'attachment; filename="mask_{study_id}.nii.gz"'},
    )


# --------------------------------------------------------------------------
# Built frontend (mounted last so /api routes take precedence)
# --------------------------------------------------------------------------

FRONTEND_DIST = config.PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
