# Assessing Loss Functions for Multiclass Liver and Tumor Segmentation Using 3D U-Net

Code and per-case results for the paper

> Mrugendra Naik, Yashika Dhawral, Anushka Unde, Suja Jayachandran.
> *Assessing Loss Functions for Multiclass Liver and Tumor Segmentation Using 3D U-Net.*
> Department of Computer Engineering, Vidyalankar Institute of Technology, Mumbai, India.
> Manuscript under review.

We compare four loss functions for three-class (background, liver, tumor) segmentation of
abdominal CT on the 131 LiTS training volumes, with everything except the loss kept fixed:

| Loss | Setting |
|---|---|
| DiceCE | soft Dice (liver, tumor; weights 1, 3) + 0.5 × weighted CE (weights 0.05, 1, 3) |
| Dice-Focal | soft Dice (weights 1, 3) + 0.5 × focal loss (γ = 2) |
| Focal Tversky | α = 0.3, β = 0.7, γ = 0.75, class weights 1, 3 |
| CE baseline | unweighted cross-entropy |

## Main results (5-fold cross-validation, largest connected component kept)

| Loss | Liver DSC | Liver∪tumor DSC | Tumor DSC | Tumor recall |
|---|---|---|---|---|
| DiceCE | 0.9105 ± 0.0357 | 0.9176 ± 0.0352 | 0.5501 ± 0.0310 | 0.5554 |
| Dice-Focal | 0.9160 ± 0.0368 | 0.9222 ± 0.0357 | 0.5455 ± 0.0377 | 0.5658 |
| Focal Tversky | 0.9104 ± 0.0349 | 0.9178 ± 0.0347 | **0.5637 ± 0.0621** | **0.6087** |
| CE baseline | **0.9195 ± 0.0349** | **0.9263 ± 0.0346** | 0.4854 ± 0.0693 | 0.4773 |

Mean of the five fold means ± SD across folds. The three imbalance-oriented losses improve tumor
DSC over cross-entropy by 0.06–0.08 per volume (Wilcoxon signed-rank, Holm-corrected p < 10⁻⁶).
On 184 external CT scans (TCIA Colorectal-Liver-Metastases), a five-fold Focal Tversky ensemble
reached a per-case DSC of 0.949 (liver including tumor) and 0.613 (tumor).
Per-case results for every fold are in [`results/`](results/).

## Method in short

- **Network:** residual 3D U-Net (MONAI 1.3.1 `UNet`), channels 16–256, strides 2, two residual
  units per level, instance norm, PReLU; 4.8 M parameters, trained from scratch.
- **Preprocessing:** RAS orientation, resampling to 1.5 × 1.5 × 1.0 mm, HU window [−200, 200]
  scaled to [0, 1], crop to the body.
- **Training:** 160 × 160 × 96 patches with class-aware sampling (background / liver / tumor =
  0.2 / 0.4 / 0.4), flips, rotations, affine and intensity augmentation; AdamW, 3 × 10⁻⁴ with
  1000-step warm-up and cosine decay; 200 epochs × 250 steps; batch = 2 volumes × 2 patches;
  mixed precision with the loss in float32; gradient clipping at norm 12.
- **Evaluation:** 5-fold cross-validation (seed 42), last-epoch model (no checkpoint selection),
  sliding-window inference with Gaussian blending, scored both raw and after keeping the
  largest connected liver+tumor component. DSC, IoU, precision, recall, HD95, ASSD.

## Setup

Tested on Windows 10/11 with Python 3.10 and an NVIDIA RTX 4090 (24 GB).

```
python -m venv venv
venv\Scripts\activate                 (Linux/macOS: source venv/bin/activate)
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Data

The CT data are not included in this repository; download them from the original sources.

- **LiTS** (training): the 131 training volumes of the Liver Tumor Segmentation Benchmark
  (Bilic et al., *Medical Image Analysis* 2023). Put them in this layout, with each label
  having the same file name as its CT volume:

  ```
  D:\LIVERLAST\LiTS\imagesTr\volume-0.nii ... volume-130.nii
  D:\LIVERLAST\LiTS\labelsTr\volume-0.nii ... volume-130.nii
  ```

- **Colorectal-Liver-Metastases** (external test): The Cancer Imaging Archive,
  https://doi.org/10.7937/QXK2-QG03 (Simpson et al., *Scientific Data* 2024).

Check the setup with:

```
python check_setup.py --root D:\LIVERLAST
```

It should report 131 matched pairs and end with `ALL GOOD`.

## Running the experiments

One loss, one fold (about 4 hours on an RTX 4090):

```
python train.py --root D:\LIVERLAST --loss dicece --folds 1 --workers 2
```

`--loss` is one of `dicece`, `dicefocal`, `focaltversky`, `ce`. Add `--resume` to continue an
interrupted run. To train all four losses on all five folds and compute the statistics:

```
run_all.bat
```

Statistics (fold means, bootstrap CIs, paired Wilcoxon tests with Holm correction):

```
python stats_tests.py --eval D:\LIVERLAST\results\eval
```

Figures of example slices (CT, reference and prediction) for the external set:

```
python render_examples.py --images <CT folder> --labels <label folder> --pred <prediction folder> --cases 1043 1082 --out figures
```



## External validation (TCIA Colorectal-Liver-Metastases)

The Focal Tversky models were tested on the Colorectal-Liver-Metastases collection
(Memorial Sloan Kettering Cancer Center; contrast-enhanced portal venous phase CT),
which was never used during training or development. Each scan is segmented by all five
fold models, their softmax probabilities are averaged, the largest connected liver+tumor
component is kept, and the result is scored in the original image space at native voxel
spacing. The reference masks are the expert liver and tumor segmentations; the liver vessels
are not counted as liver.

1. Download the collection from TCIA (https://doi.org/10.7937/QXK2-QG03) with the NBIA Data Retriever.
2. Train the five Focal Tversky folds (`python train.py --loss focaltversky`) or download the
   trained models from the release, and put them in `D:\LIVERLAST\results\focaltversky\fold_k\last.pth`.
3. Set the paths at the top of `run_crlm.bat`, then run:

       run_crlm.bat inspect      (optional: lists the segment names found)
       run_crlm.bat              (conversion, prediction and scoring)

| Scans | Liver DSC | Liver∪tumor DSC | Tumor DSC (per case) | Tumor DSC (global) |
|---|---|---|---|---|
| 184 | 0.9454 | 0.9491 | 0.6132 | 0.779 |

Per-case and summary scores are in [`results/external/`](results/external/).


## Demo application

[`tumordetector/`](tumordetector/) is a clinician-facing web application (FastAPI backend,
React frontend) that runs the five Focal Tversky models from this paper: upload a CT volume
and get the liver and tumour segmentation, volumes, tumour burden, a lesion table and a PDF
report. See [`tumordetector/README.md`](tumordetector/README.md) for setup.


## Repository contents

| File | Purpose |
|---|---|
| `train.py` | training, cross-validation and per-case evaluation |
| `losses.py` | the four loss configurations |
| `data.py` | case list, folds and MONAI transforms |
| `stats_tests.py` | fold statistics, bootstrap CIs, Wilcoxon + Holm tests, LaTeX tables |
| `check_setup.py` | checks packages, GPU and data layout |
| `render_examples.py` | example-slice figures |
| `run_all.bat` | runs every loss and fold, then the statistics |
| `results/` | per-case CSVs and training histories from the paper's runs |
| `convert_crlm.py` | converts the TCIA DICOM scans and expert segmentations to NIfTI |
| `predict_test.py` | five-fold ensemble inference with largest-connected-component post-processing |
| `score_external.py` | scores the external predictions at native resolution |
| `run_crlm.bat` | runs the whole external test |
| `tumordetector/` | web application running the paper's models |

## Citation

If you use this code, please cite the paper (citation details will be added once it is published).

## License

MIT, see [LICENSE](LICENSE).
