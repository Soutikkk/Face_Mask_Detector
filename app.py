import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from mask_classifier import MaskClassifier


WINDOW_TITLE = "Face Mask Detector"
DEFAULT_MIN_FACE_SIZE = 40


def load_face_detector():
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(str(cascade_path))
    if face_detector.empty():
        raise RuntimeError("Could not load OpenCV's face detector.")
    return face_detector


def mark_faces(
    frame, face_detector, classifier=None, *, min_mask_score=None,
    min_face_size=DEFAULT_MIN_FACE_SIZE,
):
    return len(_annotate_faces(frame, face_detector, classifier, min_mask_score, min_face_size))


def _annotate_faces(frame, face_detector, classifier, min_mask_score, min_face_size):
    if min_face_size > min(frame.shape[:2]):
        return []
    grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(grayscale, minSize=(min_face_size, min_face_size))
    predictions = [None] * len(faces)
    if classifier is not None:
        predictions = [
            classifier.predict(frame[y:y + height, x:x + width])
            for x, y, width, height in faces
        ]

    detections = []
    for box, prediction in zip(faces, predictions):
        x, y, width, height = map(int, box)
        detection = {"box": {"x": x, "y": y, "width": width, "height": height}}
        color = (0, 200, 0)
        if prediction is not None:
            label, confidence = prediction
            if min_mask_score is not None and confidence < min_mask_score:
                label = "Uncertain"
                color = (0, 165, 255)
            elif label == "No mask":
                color = (0, 0, 255)
            detection["mask"] = {"label": label, "score": confidence}
            cv2.putText(
                frame, f"{label} {confidence:.0%}", (x, max(18, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
            )
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        detections.append(detection)
    return detections


def run_image(
    image_path, output_path, classifier=None, *, min_mask_score=None,
    json_report=False, min_face_size=DEFAULT_MIN_FACE_SIZE,
):
    if output_path is None and not json_report:
        raise ValueError("An output path is required unless a JSON report is requested.")
    if output_path is not None and not cv2.haveImageWriter(output_path.suffix):
        raise RuntimeError("Choose a supported output extension such as .png or .jpg.")
    image_data = np.frombuffer(image_path.read_bytes(), dtype=np.uint8)
    frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR) if image_data.size else None
    if frame is None:
        raise RuntimeError(f"Could not decode image: {image_path}")

    detections = _annotate_faces(frame, load_face_detector(), classifier, min_mask_score, min_face_size)
    if output_path is not None:
        success, encoded_image = cv2.imencode(output_path.suffix, frame)
        if not success:
            raise RuntimeError(f"Could not encode image: {output_path}")
        with output_path.open("xb") as output_file:
            output_file.write(encoded_image.tobytes())
    if json_report:
        report = {
            "output": str(output_path) if output_path is not None else None,
            "face_count": len(detections),
            "faces": detections,
        }
        if classifier is not None:
            labels = Counter(detection["mask"]["label"] for detection in detections)
            report["mask_counts"] = {
                "mask": labels["Mask"],
                "no_mask": labels["No mask"],
                "uncertain": labels["Uncertain"],
            }
        print(json.dumps(report))
    else:
        print(f"Faces detected: {len(detections)}. Saved image to {output_path}")


def run_camera(
    camera_index, classifier=None, *, min_mask_score=None,
    min_face_size=DEFAULT_MIN_FACE_SIZE, mirror=False, show_fps=False,
):
    face_detector = load_face_detector()

    camera = cv2.VideoCapture(camera_index)
    preview_opened = False
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {camera_index}.")

        sample_started = perf_counter() if show_fps else None
        frames_in_sample = 0
        fps = None
        while True:
            captured, frame = camera.read()
            if not captured:
                raise RuntimeError(f"Could not read a frame from camera {camera_index}.")

            if mirror:
                frame = cv2.flip(frame, 1)
            mark_faces(
                frame, face_detector, classifier,
                min_mask_score=min_mask_score, min_face_size=min_face_size,
            )
            if sample_started is not None:
                frames_in_sample += 1
                now = perf_counter()
                elapsed = now - sample_started
                if elapsed >= 1:
                    fps = frames_in_sample / elapsed
                    sample_started = now
                    frames_in_sample = 0
                if fps is not None:
                    position = (8, max(18, frame.shape[0] - 8))
                    text = f"FPS: {fps:.1f}"
                    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW_TITLE, frame)
            preview_opened = True
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        if preview_opened:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Detect faces in a webcam feed or image.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, help="Webcam index (default: 0).")
    source.add_argument("--image", type=Path, help="Path to an input image.")
    parser.add_argument("--mirror", action="store_true", help="Mirror the webcam preview horizontally.")
    parser.add_argument("--show-fps", action="store_true", help="Show the webcam preview's processing rate.")
    parser.add_argument("--output", type=Path, help="Path for the annotated image (optional with --json).")
    parser.add_argument("--json", action="store_true", help="Print a JSON report in photo mode.")
    parser.add_argument("--mask-model", type=Path, help="Path to the ONNX mask classifier.")
    parser.add_argument(
        "--min-face-size", type=int, default=DEFAULT_MIN_FACE_SIZE, metavar="PIXELS",
        help="Minimum face width and height in pixels (default: %(default)s).",
    )
    parser.add_argument(
        "--min-mask-score", type=float,
        help="Mark predictions below this score as Uncertain (0.5 to 1, requires --mask-model).",
    )
    args = parser.parse_args()
    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be zero or greater")
    if args.min_face_size <= 0:
        parser.error("--min-face-size must be a positive whole number")
    if args.mirror and args.image is not None:
        parser.error("--mirror is only available in webcam mode")
    if args.show_fps and args.image is not None:
        parser.error("--show-fps is only available in webcam mode")
    if args.image is not None and args.output is None and not args.json:
        parser.error("--image requires --output unless --json is set")
    if args.output is not None and args.image is None:
        parser.error("--output requires --image")
    if args.json and args.image is None:
        parser.error("--json requires --image")
    if args.min_mask_score is not None:
        if not 0.5 <= args.min_mask_score <= 1:
            parser.error("--min-mask-score must be between 0.5 and 1")
        if args.mask_model is None:
            parser.error("--min-mask-score requires --mask-model")

    try:
        classifier = MaskClassifier(args.mask_model) if args.mask_model is not None else None
        if args.image is not None:
            run_image(
                args.image, args.output, classifier,
                min_mask_score=args.min_mask_score, json_report=args.json,
                min_face_size=args.min_face_size,
            )
        else:
            run_camera(
                args.camera or 0, classifier,
                min_mask_score=args.min_mask_score, min_face_size=args.min_face_size,
                mirror=args.mirror, show_fps=args.show_fps,
            )
    except (OSError, RuntimeError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
