# Face Mask Detector

A Python project for detecting faces in webcam feeds and photos and classifying whether they are wearing face masks.

The app draws a box around each detected face and can optionally label it as wearing a mask or not wearing one.

## Run locally

Create a virtual environment with `python -m venv .venv` and activate it. In PowerShell, run `.\.venv\Scripts\Activate.ps1`.

```powershell
python -m pip install -r requirements.txt
python app.py
```

Use `python app.py --camera 1` to select a different camera. Press `Q` or `Esc`, or close the preview window, to quit.

Run `python app.py --mirror` for a horizontally mirrored webcam preview. Face boxes and labels are drawn after the flip so the text stays readable.

Run `python app.py --show-fps` to display the number of frames the preview processes per second. The counter appears after the first second and updates about once a second.

The app processes frames locally and displays them in the preview window.

Use `--min-face-size 80` to look for faces at least 80 pixels wide and tall. The option works with webcam and photo modes. The default is 40 pixels.

## Annotate a photo

```powershell
python app.py --image "photo.jpg" --output "annotated.png"
```

The app prints the number of detected faces and saves a new image with their bounding boxes. Choose a new output file in an existing folder.

Add `--json` to print a machine-readable report to standard output. Include `--output` to save an annotated image, or omit it to print the report only.

```powershell
python app.py --image "photo.jpg" --output "annotated.png" --json
python app.py --image "photo.jpg" --json
```

The report contains `output`, `face_count`, and a `faces` array. `output` is `null` when no image is saved. Each face has a `box` with pixel coordinates `x`, `y`, `width`, and `height`. With `--mask-model`, each face also has a `mask` with its `label` and the model `score` on a 0-to-1 scale.

With `--mask-model`, the report also includes `mask_counts` with totals for `mask`, `no_mask`, and `uncertain`. The totals use the same labels as the per-face results, including any `--min-mask-score` threshold.

## Classify face masks

Install the optional dependency and download [mask_detector.onnx](https://huggingface.co/Dao-Dung/face-mask-detector-onnx/blob/7f17625a18e809737e4ac44d39fc949994c4c1d1/mask_detector.onnx) to the project folder. The [MobileNetV2 model card](https://huggingface.co/Dao-Dung/face-mask-detector-onnx) credits the original Face-Mask-Detection project and includes its MIT license.

```powershell
python -m pip install -r requirements-mask.txt
python app.py --mask-model "mask_detector.onnx"
python app.py --image "photo.jpg" --output "classified.png" --mask-model "mask_detector.onnx"
```

The classifier runs locally and labels each detected face with a prediction and model score. Faces missed by the OpenCV detector cannot be classified.

Add `--min-mask-score 0.80` to either command to mark predictions below 80% as **Uncertain** in orange. The option accepts scores from `0.5` to `1`. By default the app displays the model's highest-scoring label for each detected face.

## Run the tests

```powershell
python -m unittest discover -s tests -v
```

The tests use the base dependencies and run without a camera or a model download.
