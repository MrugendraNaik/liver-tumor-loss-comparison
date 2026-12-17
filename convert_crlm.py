"""Convert the TCIA Colorectal-Liver-Metastases (CRLM) collection to NIfTI.

Input : the folder written by the NBIA Data Retriever (one folder per series,
        CT series = many .dcm files, segmentation = one DICOM-SEG .dcm file).
Output: <out>/imagesTs/test-volume-<N>.nii   CT in Hounsfield units
        <out>/labelsTs/test-volume-<N>.nii   0 background, 1 liver, 2 tumor
        <out>/cases.csv                      N, PatientID, segment names used
where N is the number in the patient ID (CRLM-CT-1001 -> 1001).

The label volume is built on exactly the CT grid. Segments are classified by
their names: tumor/lesion/metastasis -> 2, liver -> 1, and future liver
remnant and vessels are ignored (use --vessels-as-liver to count hepatic and
portal vein segments as liver, as LiTS does for vessels inside the liver).

Step 1, look at the segment names first:
  python convert_crlm.py --dicom D:\\LIVERLAST\\CRLM\\manifest-xxxx --inspect
Step 2, convert:
  python convert_crlm.py --dicom D:\\LIVERLAST\\CRLM\\manifest-xxxx --out D:\\LIVERLAST\\CRLM_nifti
"""
import argparse
import csv
import os
import re
from collections import defaultdict

import numpy as np
import pydicom
import SimpleITK as sitk

TUMOR_WORDS = ("tumor", "tumour", "lesion", "metast", "crlm", "nodule", "mass")
VESSEL_WORDS = ("portal", "hepatic", "vein", "vessel", "ivc", "cava", "artery")
IGNORE_WORDS = ("remnant", "flr", "future")


def classify(label):
    l = label.lower()
    if any(w in l for w in IGNORE_WORDS):
        return "ignore"
    if any(w in l for w in TUMOR_WORDS):
        return "tumor"
    if any(w in l for w in VESSEL_WORDS):
        return "vessel"
    if "liver" in l or "parenchyma" in l:
        return "liver"
    return "unknown"


def scan(root):
    """PatientID -> {'ct': {SeriesUID: folder}, 'seg': [file, ...]}"""
    pats = defaultdict(lambda: {"ct": {}, "seg": []})
    for d, _, files in os.walk(root):
        dcms = [f for f in files if f.lower().endswith(".dcm")]
        if not dcms:
            continue
        try:
            h = pydicom.dcmread(os.path.join(d, dcms[0]), stop_before_pixels=True)
        except Exception:
            continue
        pid, mod = str(h.get("PatientID", "")), str(h.get("Modality", ""))
        if mod == "CT":
            pats[pid]["ct"][str(h.SeriesInstanceUID)] = d
        elif mod == "SEG":
            pats[pid]["seg"] += [os.path.join(d, f) for f in dcms]
    return pats


def read_ct(folder, series_uid):
    reader = sitk.ImageSeriesReader()
    names = reader.GetGDCMSeriesFileNames(folder, series_uid)
    if not names:
        names = reader.GetGDCMSeriesFileNames(folder)
    reader.SetFileNames(names)
    return reader.Execute()


def referenced_series(seg):
    try:
        return str(seg.ReferencedSeriesSequence[0].SeriesInstanceUID)
    except (AttributeError, IndexError):
        return None


def per_segment_masks(seg, ct):
    """Union of all segments of each kind (liver, tumor, vessel, ignore) on the CT grid."""
    shape = ct.GetSize()[::-1]
    frames = seg.pixel_array
    frames = (frames[None] if frames.ndim == 2 else frames) > 0
    kind = {int(s.SegmentNumber): classify(str(s.get("SegmentLabel", ""))) for s in seg.SegmentSequence}
    out = {}
    shared = seg.get("SharedFunctionalGroupsSequence", [None])[0]
    for i, fg in enumerate(seg.PerFrameFunctionalGroupsSequence):
        k = kind[int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber)]
        pos = fg.get("PlanePositionSequence") or (shared.get("PlanePositionSequence") if shared else None)
        zi = int(round(ct.TransformPhysicalPointToContinuousIndex([float(v) for v in pos[0].ImagePositionPatient])[2]))
        if 0 <= zi < shape[0]:
            out.setdefault(k, np.zeros(shape, bool))[zi] |= frames[i]
    return out


def seg_to_labels(seg, ct, vessels_as_liver=False):
    """Paint each SEG frame onto the CT grid. Returns (z,y,x) uint8 array and segment info."""
    shape = ct.GetSize()[::-1]                                # (z, y, x)
    if int(seg.Rows) != shape[1] or int(seg.Columns) != shape[2]:
        raise ValueError(f"SEG frame size {seg.Rows}x{seg.Columns} differs from CT slice {shape[1]}x{shape[2]}")
    frames = seg.pixel_array
    if frames.ndim == 2:
        frames = frames[None]
    if str(seg.get("SegmentationType", "BINARY")) == "FRACTIONAL":
        frames = frames > 0.5 * float(seg.get("MaximumFractionalValue", 255))
    else:
        frames = frames > 0

    kind = {}
    for s in seg.SegmentSequence:
        name = str(s.get("SegmentLabel", "")) or str(s.get("SegmentDescription", ""))
        k = classify(name)
        if k == "vessel" and vessels_as_liver:
            k = "liver"
        kind[int(s.SegmentNumber)] = (name, k)

    masks = {"liver": np.zeros(shape, bool), "tumor": np.zeros(shape, bool)}
    shared = seg.get("SharedFunctionalGroupsSequence", [None])[0]
    for i, fg in enumerate(seg.PerFrameFunctionalGroupsSequence):
        num = int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        k = kind[num][1]
        if k not in masks:
            continue
        pos = fg.get("PlanePositionSequence") or (shared.get("PlanePositionSequence") if shared else None)
        ipp = [float(v) for v in pos[0].ImagePositionPatient]
        x, y, z = ct.TransformPhysicalPointToContinuousIndex(ipp)
        zi = int(round(z))
        if abs(x) > 0.5 or abs(y) > 0.5 or abs(z - zi) > 0.25 or not 0 <= zi < shape[0]:
            raise ValueError(f"frame {i} does not line up with a CT slice (index {x:.2f}, {y:.2f}, {z:.2f})")
        masks[k][zi] |= frames[i]
    lab = np.zeros(shape, np.uint8)
    lab[masks["liver"]] = 1
    lab[masks["tumor"]] = 2
    return lab, kind


def seg_header(f):
    return pydicom.dcmread(f, stop_before_pixels=True)


def seg_set(h):
    """'expert' for the original CRLM masks (Tumor_N / Liver Remnant), 'other' otherwise."""
    labels = [str(s.get("SegmentLabel", "")) for s in h.SegmentSequence]
    if any(l.lower().startswith("tumor_") for l in labels) or any("remnant" in l.lower() for l in labels):
        return "expert"
    return "other"


def choose_seg(files, want):
    """Pick the segmentation file of the requested set ('expert' or 'other')."""
    cands = [f for f in files if seg_set(seg_header(f)) == want]
    return cands[0] if cands else None


def case_number(pid):
    m = re.findall(r"\d+", pid)
    return int(m[-1]) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom", required=True, help="folder downloaded with the NBIA Data Retriever")
    ap.add_argument("--out", default=None)
    ap.add_argument("--inspect", action="store_true", help="only list the segment names found")
    ap.add_argument("--vessels-as-liver", action="store_true")
    ap.add_argument("--seg-set", choices=["expert", "other"], default="expert",
                    help="expert = original masks with Tumor_N segments (default); other = the Liver/Mass set")
    args = ap.parse_args()

    pats = scan(args.dicom)
    print(f"{len(pats)} patients found")
    if args.inspect:
        groups = defaultdict(lambda: {"files": 0, "patients": set(), "desc": set(), "made_by": set()})
        for pid, p in sorted(pats.items()):
            for f in p["seg"]:
                h = seg_header(f)
                labels = tuple(sorted({re.sub(r"_\d+$", "_N", str(s.get("SegmentLabel", ""))) for s in h.SegmentSequence}))
                g = groups[(seg_set(h), labels)]
                g["files"] += 1
                g["patients"].add(pid)
                g["desc"].add(str(h.get("SeriesDescription", "")))
                g["made_by"].add(f"{h.get('Manufacturer', '')} / {h.get('ManufacturerModelName', '')} / "
                                 f"{h.get('SoftwareVersions', '')} / {h.get('ContentCreatorName', '')}")
        print("\nsegmentation sets found:")
        for (kind, labels), g in sorted(groups.items()):
            print(f"\n  [{kind}] segments: {', '.join(labels)}")
            print(f"    files: {g['files']}, patients: {len(g['patients'])}")
            print(f"    series descriptions: {sorted(g['desc'])[:5]}")
            print(f"    created by: {sorted(g['made_by'])[:3]}")
        exp = {pid for pid, p in pats.items() if any(seg_set(seg_header(f)) == "expert" for f in p["seg"])}
        print(f"\npatients with the expert set: {len(exp)} of {len(pats)}")
        missing = sorted(set(pats) - exp)
        if missing:
            print("  without it:", ", ".join(missing))
        # does the expert liver mask contain the vessels and the tumors?
        print("\noverlap check on the first 5 patients with the expert set:")
        for pid in sorted(exp)[:5]:
            p = pats[pid]
            seg = pydicom.dcmread(choose_seg(p["seg"], "expert"))
            ref = referenced_series(seg)
            uid = ref if ref in p["ct"] else max(p["ct"], key=lambda u: len(os.listdir(p["ct"][u])))
            ct = read_ct(p["ct"][uid], uid)
            m = per_segment_masks(seg, ct)
            liver = m.get("liver")
            def frac(k):
                if k not in m or liver is None or m[k].sum() == 0:
                    return "n/a"
                return f"{100 * (m[k] & liver).sum() / m[k].sum():.0f}%"
            print(f"  {pid}: inside the liver mask -> tumor {frac('tumor')}, vessels {frac('vessel')}")
        return

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.dicom)), "CRLM_nifti")
    os.makedirs(os.path.join(out, "imagesTs"), exist_ok=True)
    os.makedirs(os.path.join(out, "labelsTs"), exist_ok=True)
    rows, problems = [], []
    for pid, p in sorted(pats.items()):
        n = case_number(pid)
        img_path = os.path.join(out, "imagesTs", f"test-volume-{n}.nii")
        lab_path = os.path.join(out, "labelsTs", f"test-volume-{n}.nii")
        try:
            if not p["seg"] or not p["ct"]:
                raise ValueError("missing CT or SEG series")
            seg_file = choose_seg(p["seg"], args.seg_set)
            if seg_file is None:
                raise ValueError(f"no '{args.seg_set}' segmentation for this patient")
            seg = pydicom.dcmread(seg_file)
            ref = referenced_series(seg)
            uid = ref if ref in p["ct"] else max(p["ct"], key=lambda u: len(os.listdir(p["ct"][u])))
            ct = read_ct(p["ct"][uid], uid)
            lab, kind = seg_to_labels(seg, ct, args.vessels_as_liver)
            sitk.WriteImage(ct, img_path)
            lab_img = sitk.GetImageFromArray(lab)
            lab_img.CopyInformation(ct)
            sitk.WriteImage(lab_img, lab_path)
            used = "; ".join(f"{nm}={k}" for nm, k in kind.values())
            rows.append({"N": n, "PatientID": pid, "slices": ct.GetSize()[2],
                         "spacing": "x".join(f"{v:.2f}" for v in ct.GetSpacing()),
                         "liver_vox": int((lab == 1).sum()), "tumor_vox": int((lab == 2).sum()), "segments": used})
            print(f"[{pid}] -> test-volume-{n}  {ct.GetSize()}  liver {rows[-1]['liver_vox']}  tumor {rows[-1]['tumor_vox']}")
            if rows[-1]["liver_vox"] == 0 or rows[-1]["tumor_vox"] == 0:
                print("   WARNING: empty liver or tumor mask, check the segment names")
        except Exception as e:
            problems.append(f"{pid}: {e}")
            print(f"[{pid}] SKIPPED: {e}")
    with open(os.path.join(out, "cases.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["N", "PatientID", "slices", "spacing", "liver_vox", "tumor_vox", "segments"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nconverted {len(rows)} patients into {out}")
    if problems:
        print("problems:\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    main()
