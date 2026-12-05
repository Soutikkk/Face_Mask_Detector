<h1 align="center">Face Mask Detector</h1>

<p align="center">
  Detect faces in photos or a live webcam feed, add optional mask labels, and export results as images or JSON.
</p>

<p align="center">
  <a href="https://github.com/Soutikkk/Face_Mask_Detector/actions/workflows/tests.yml"><img src="https://github.com/Soutikkk/Face_Mask_Detector/actions/workflows/tests.yml/badge.svg?branch=main" alt="GitHub Actions test status"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#webcam-and-photos">Webcam and photos</a> ·
  <a href="#mask-classification">Mask classification</a> ·
  <a href="#json-reports">JSON reports</a>
</p>

<p align="center">
  <img src="docs/detection-demo.jpg" alt="Face Mask Detector output showing a red face box and No mask label on a portrait of astronaut Eileen Collins" width="400">
  <br>
  <sub>Actual photo-mode output. <a href="https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut">NASA portrait via scikit-image</a>.</sub>
</p>

## Quick start

Use Python 3.12, the version tested on Windows in GitHub Actions.

```powershell
git clone https://github.com/Soutikkk/Face_Mask_Detector.git
cd Face_Mask_Detector
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. Use the photo command below if you have no webcam.

## Webcam and photos

```powershell
python app.py --camera 0 --mirror --show-fps
python app.py --image "photo.jpg" --output "annotated.png"
```

| Option | What it does |
| --- | --- |
| `--camera N` | Select a webcam. The default index is `0`. |
| `--mirror` | Flip the webcam preview horizontally while keeping text readable. |
| `--show-fps` | Display the webcam processing rate, updated about once a second. |
| `--min-face-size PIXELS` | Set the minimum face width and height for either mode. The default is `40` pixels. |
| `--output PATH` | Save an annotated photo to a new file in an existing directory. |

Press **Q** or **Esc**, or close the preview window, to quit. Webcam frames and photos are processed locally. The webcam preview is never saved, and photo mode preserves the original file.

## Mask classification

Download [`mask_detector.onnx`](https://huggingface.co/Dao-Dung/face-mask-detector-onnx/resolve/7f17625a18e809737e4ac44d39fc949994c4c1d1/mask_detector.onnx) into the project folder and install the optional ONNX Runtime dependency.

```powershell
python -m pip install -r requirements-mask.txt
python app.py --mask-model "mask_detector.onnx"
python app.py --image "photo.jpg" --output "classified.png" --mask-model "mask_detector.onnx" --min-mask-score 0.80
```

OpenCV locates faces first. The MobileNetV2 model then labels each detected face as **Mask** or **No mask**. Set `--min-mask-score` to a value from `0.5` to `1` to display scores below that threshold as **Uncertain**. The overlay rounds scores to whole percentages. Lighting, camera angle, and face size can affect detection and classification.

## JSON reports

Use `--json` in photo mode to print a report to standard output. Add `--output "annotated.png"` to save an image alongside the report.

```powershell
python app.py --image "photo.jpg" --json
python app.py --image "photo.jpg" --json --mask-model "mask_detector.onnx"
```

<details>
<summary>Example report from the demo photo</summary>

```json
{
  "output": null,
  "face_count": 1,
  "faces": [
    {
      "box": {"x": 177, "y": 66, "width": 95, "height": 95},
      "mask": {"label": "No mask", "score": 0.9971275925636292}
    }
  ],
  "mask_counts": {"mask": 0, "no_mask": 1, "uncertain": 0}
}
```

Box coordinates are in pixels from the top left. `output` is `null` when only the report is requested. The per-face `mask` field and the report's `mask_counts` appear when a model is enabled.

</details>

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| PowerShell blocks environment activation | Use `.\.venv\Scripts\python.exe` in place of `python` in the commands above. |
| The webcam does not open | Check camera permissions, close other apps using the webcam, or try `--camera 1`. |
| No faces are detected | Try a well-lit, front-facing photo, or reduce `--min-face-size` for smaller faces. |
| The model does not load | Check the model path and install `requirements-mask.txt` in the active environment. |
| An annotated photo will not save | Pick a new filename with a supported extension such as `.png` or `.jpg`. The app preserves existing files. |

## Tests and credits

```powershell
python -m unittest discover -s tests -v
```

The regression suite runs with the base dependencies and uses simulated webcam frames for preview tests. Detection uses OpenCV's bundled frontal-face cascade. The optional ONNX model is a conversion of Chandrika Deb's MIT-licensed Face-Mask-Detection model. [Model card and license](https://huggingface.co/Dao-Dung/face-mask-detector-onnx)
