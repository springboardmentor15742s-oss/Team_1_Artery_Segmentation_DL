# Artery Segmentation and Vessel Structure Pipeline

This project adds configurable PyTorch U-Net and Attention U-Net training, artery-mask generation, conservative mask post-processing, centerline extraction, approximate vessel-diameter estimation, and authenticated FastAPI endpoints. Predictions and measurements are not diagnoses, and no segmentation accuracy is implied without evaluation against ground truth.

## Dataset status and annotation support

The dataset folders currently present in this checkout contain only `.gitkeep` files: `dataset\training\images`, `dataset\training\1st_manual`, `dataset\training\mask`, `dataset\test\images`, and `dataset\test\mask`. There is no validation directory, no ARCADE image, and no annotation file to inspect, so training and evaluation cannot be performed on the intended dataset in this checkout. No sample data or results have been substituted.

The loader accepts either:

- A COCO instances JSON file with polygon segmentations or **uncompressed** RLE, paired with its image directory. Multiple annotation polygons for an image are combined into one artery mask. Compressed COCO RLE is rejected with an explicit message.
- A directory of binary/label mask images paired by filename stem with the image directory. Image/mask dimensions must agree before resizing.

These are supported input formats, not a claim that the unavailable ARCADE download uses either format. First inspect the actual annotation files and point each command at the artery-segmentation task's corresponding split. A COCO file with multiple categories requires explicit category IDs (for example, `--train-category-ids 1 --validation-category-ids 1`) so unrelated syntax/stenosis labels are not merged into the artery masks. A held-out test split is never accepted by the training CLI.

Before training, identify the actual ARCADE **artery-segmentation** image/annotation split and inspect annotation categories and encoding. The existing `training\1st_manual` and `training\mask` folders are empty placeholders and their names do not establish what annotation format or task the dataset uses. If the labeled training data has no provided validation split, make a non-overlapping validation subset **from the labeled training data only** and leave the test split untouched until model selection is complete. Do not use syntax/stenosis targets as artery masks.

## Windows PowerShell setup

From the repository root:

```powershell
if (-not (Test-Path .\backend\venv\Scripts\python.exe)) {
    py -3.11 -m venv .\backend\venv
}
.\backend\venv\Scripts\python.exe -m pip install --upgrade pip
.\backend\venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
```

The `torch` requirement installs PyTorch. The default `--device auto` selects CUDA when PyTorch reports it available, otherwise CPU. For a CUDA-specific installation, use the matching command from the official PyTorch installation selector, then install the remaining `backend\requirements.txt` dependencies.

## Train a model

Run from the `backend` directory. Replace the example annotation paths below with the actual artery-segmentation training and validation locations. Each annotation argument is either a COCO JSON file or a paired-mask directory. Do not set either split to the test data.

```powershell
Set-Location .\backend
$trainImages = "..\dataset\training\images"
$trainAnnotations = "..\dataset\training\annotations.json"
$validationImages = "..\dataset\validation\images"
$validationAnnotations = "..\dataset\validation\annotations.json"

.\venv\Scripts\python.exe -m app.segmentation.cli train `
    --train-images $trainImages `
    --train-annotations $trainAnnotations `
    --validation-images $validationImages `
    --validation-annotations $validationAnnotations `
    --model unet `
    --image-size 512 `
    --batch-size 4 `
    --learning-rate 0.0001 `
    --epochs 50 `
    --device auto `
    --checkpoint .\models\unet_best.pth `
    --history .\models\training_history.json
```

Use `--model attention_unet` for the attention-gated model. Image sizes must be at least 16 pixels and divisible by 16. Training applies paired flips and right-angle rotations only to the training split. Validation is not augmented; the test split is not read by the trainer. The best checkpoint is selected by validation Dice, and the JSON history records train/validation loss, Dice, and IoU for each epoch. No checkpoint is created until training actually runs.

For datasets that provide paired binary mask files instead of COCO JSON, set `--train-annotations` and `--validation-annotations` to the corresponding mask directories. Each mask filename stem must match exactly one image filename stem.

## Predict, post-process, and extract vessel structures

Run from `backend` after a checkpoint exists:

```powershell
.\venv\Scripts\python.exe -m app.segmentation.cli predict `
    --checkpoint .\models\unet_best.pth `
    --input ..\path\to\angiography_images `
    --output-dir .\outputs `
    --threshold 0.5 `
    --opening-size 1 `
    --closing-size 1 `
    --min-component-size 0 `
    --max-hole-size 0
```

The conservative defaults disable morphology and component/hole filtering to avoid removing thin vessels. Increase `--opening-size`, `--closing-size`, `--min-component-size`, or `--max-hole-size` only after inspecting before/after outputs. Outputs include separate raw, processed, and skeleton PNGs, an overlay, and per-image JSON measurements. `--ground-truth-dir <mask-folder>` additionally writes raw/processed Dice and IoU to `evaluation.json`; ground-truth dimensions must match the original image. Skeleton lengths and coordinates are in pixels, not physical units without image calibration. Extracted structures are not a medical diagnosis.

## Extract a centerline and estimate vessel diameter from a mask

The current `dataset\training\mask` and `dataset\test\mask` folders contain only `.gitkeep` placeholders, so add or locate an actual binary mask image before running this script. From the repository root in the VS Code integrated terminal, run:

```powershell
.\backend\venv\Scripts\python.exe .\backend\extract_centerline.py `
    .\path\to\artery_mask.png `
    --output .\backend\processed\artery_centerline.png
```

Replace the example input path with the actual mask location. OpenCV reads the image and treats every nonzero pixel as vessel foreground. By default, the script removes only isolated one-pixel components; connected branches and larger disconnected vessels remain, and morphology is disabled to preserve thin arteries. Pass an odd `--opening-size` or `--closing-size` greater than `1` to apply the corresponding morphological operation after visually checking that it preserves the vessels. `--min-component-size 0` preserves even isolated pixels. The script saves the cleaned mask, one-pixel-wide centerline, centerline-on-mask overlay, diameter visualization, JSON report, and CSV report beside the requested centerline path. If `--output` is omitted, it saves `<mask-name>_centerline.png` beside the input. It never overwrites the source mask.

Skeletonization repeatedly thins the binary vessel region while preserving its shape and connectivity, leaving a one-pixel-wide representation of its branches. At each centerline pixel, the Euclidean distance transform gives the straight-line distance to the nearest background pixel. Twice that distance is used as the approximate local diameter in pixels. Junction pixels are excluded from the diameter summary because branch geometry can inflate their values. This project has no calibration metadata reader or known pixel spacing, so its physical-millimeter values remain null; it does not assume or invent a conversion.

The authenticated `POST /api/segmentation/analyze-mask` endpoint accepts an existing mask image without requiring a trained model. It returns the centerline and diameter measurements and writes these files under `backend\processed\vascular_analysis\<analysis-id>\`: `cleaned_mask.png`, `centerline.png`, `centerline_overlay.png`, `diameter_visualization.png`, `measurements.json`, and `measurements.csv`. Its optional `min_component_size` defaults to `2`, removing isolated one-pixel noise while retaining connected branches; set it to `0` to preserve every component. Optional odd `opening_size` and `closing_size` form fields default to `1` (disabled) so thin vessels are not unintentionally removed. The existing model-prediction endpoint also returns diameter measurements and saves the analysis outputs for its generated segmentation mask.

Run the backend on port 8001 from PowerShell:

```powershell
Set-Location .\backend
.\venv\Scripts\python.exe -m uvicorn main:app --reload --port 8001
```

Open `http://127.0.0.1:8001/docs`, authorize using a token from `/api/auth/login`, and try **POST `/api/segmentation/analyze-mask`**. Choose a segmented mask image for `file`; leave `min_component_size` at `0` unless you have visually checked that filtering small components is appropriate. The response includes the report and relative output paths. The endpoint requires no model checkpoint, unlike `/api/segmentation/predict`.

For a quick end-to-end check without existing data, the project tests create straight, branching, and empty synthetic masks:

```powershell
Set-Location .\backend
.\venv\Scripts\python.exe -m pytest .\tests\test_segmentation.py -q
```

## FastAPI integration

Start the backend from `backend` (use port 8001 when following the Swagger steps above):

```powershell
.\venv\Scripts\python.exe -m uvicorn main:app --reload --port 8001
```

The authenticated `POST /api/segmentation/predict` endpoint accepts an angiography image and optional `threshold`, `device`, `opening_size`, `closing_size`, `min_component_size`, and `max_hole_size` form fields. It returns base64-encoded mask, skeleton, and visualization images, centerline and diameter measurements, and the relative paths of saved outputs. Set `SEGMENTATION_CHECKPOINT` to the checkpoint path if it is not `backend\models\unet_best.pth`. A missing/unloadable model returns HTTP 503; invalid images return HTTP 400. The response explicitly does not assert prediction accuracy.

Example:

```powershell
$env:SEGMENTATION_CHECKPOINT = "C:\path\to\unet_best.pth"
```

## Tests and mentor demonstration

From `backend`:

```powershell
.\venv\Scripts\python.exe -m pytest .\tests\test_segmentation.py -q
```

For a demonstration, show (1) the separate training/validation paths, model choice, and saved training-history metrics; (2) a generated white-on-black raw prediction and overlay; (3) raw-versus-processed outputs and, when labels are available, before/after Dice and IoU; and (4) the skeleton PNG and JSON endpoint/branch measurements with the pixel-calibration limitation. Be explicit that results are unvalidated until measured on the held-out test split after model selection.
