from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from app import main, mark_faces, run_image
from mask_classifier import MaskClassifier


class PhotoExportTests(unittest.TestCase):
    def test_exports_photo_without_detected_faces(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            output = Path(directory) / "annotated.png"
            frame = np.zeros((80, 100, 3), dtype=np.uint8)
            success, png = cv2.imencode(".png", frame)
            self.assertTrue(success)
            source.write_bytes(png.tobytes())

            with patch("builtins.print") as output_message:
                run_image(source, output)

            saved = cv2.imdecode(np.frombuffer(output.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(saved, frame)
            output_message.assert_called_once_with(f"Faces detected: 0. Saved image to {output}")

    def test_refuses_to_overwrite_existing_output(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            output = Path(directory) / "annotated.png"
            frame = np.zeros((80, 100, 3), dtype=np.uint8)
            success, png = cv2.imencode(".png", frame)
            self.assertTrue(success)
            source.write_bytes(png.tobytes())
            output.write_bytes(b"existing file")

            with self.assertRaises(FileExistsError):
                run_image(source, output)

            self.assertEqual(output.read_bytes(), b"existing file")

    def test_rejects_corrupt_input_without_creating_output(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "corrupt.png"
            output = Path(directory) / "annotated.png"
            source.write_bytes(b"invalid image")

            with self.assertRaisesRegex(RuntimeError, "Could not decode image"):
                run_image(source, output)

            self.assertFalse(output.exists())

    def test_json_photo_output_reports_the_displayed_predictions_and_totals(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            output = Path(directory) / "annotated.png"
            success, png = cv2.imencode(".png", np.zeros((100, 220, 3), dtype=np.uint8))
            self.assertTrue(success)
            source.write_bytes(png.tobytes())
            detector = Mock()
            detector.detectMultiScale.return_value = np.array([
                [20, 30, 50, 50], [80, 30, 50, 50], [140, 30, 50, 50],
            ])
            classifier = Mock()
            classifier.predict.side_effect = [("Mask", 0.74), ("Mask", 0.85), ("No mask", 0.91)]
            args = [
                "app.py", "--image", str(source), "--output", str(output), "--json",
                "--mask-model", "model.onnx", "--min-mask-score", "0.75", "--min-face-size", "50",
            ]
            report = StringIO()
            with (
                patch("sys.argv", args),
                patch("app.load_face_detector", return_value=detector),
                patch("app.MaskClassifier", return_value=classifier),
                redirect_stdout(report),
            ):
                self.assertEqual(main(), 0)

            self.assertTrue(output.is_file())
            self.assertEqual(detector.detectMultiScale.call_args.kwargs["minSize"], (50, 50))
            self.assertEqual(json.loads(report.getvalue()), {
                "output": str(output),
                "face_count": 3,
                "faces": [
                    {"box": {"x": 20, "y": 30, "width": 50, "height": 50},
                     "mask": {"label": "Uncertain", "score": 0.74}},
                    {"box": {"x": 80, "y": 30, "width": 50, "height": 50},
                     "mask": {"label": "Mask", "score": 0.85}},
                    {"box": {"x": 140, "y": 30, "width": 50, "height": 50},
                     "mask": {"label": "No mask", "score": 0.91}},
                ],
                "mask_counts": {"mask": 1, "no_mask": 1, "uncertain": 1},
            })

    def test_json_photo_output_includes_zero_totals_when_no_faces_are_detected(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "blank.png"
            success, png = cv2.imencode(".png", np.zeros((100, 120, 3), dtype=np.uint8))
            self.assertTrue(success)
            source.write_bytes(png.tobytes())
            classifier = Mock()

            with redirect_stdout(StringIO()) as report:
                run_image(source, None, classifier, json_report=True)

            classifier.predict.assert_not_called()
            self.assertEqual(json.loads(report.getvalue()), {
                "output": None, "face_count": 0, "faces": [],
                "mask_counts": {"mask": 0, "no_mask": 0, "uncertain": 0},
            })

    def test_json_photo_mode_reports_detections_without_exporting(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            success, png = cv2.imencode(".png", np.zeros((100, 120, 3), dtype=np.uint8))
            self.assertTrue(success)
            source.write_bytes(png.tobytes())
            detector = Mock()
            detector.detectMultiScale.return_value = [(20, 30, 50, 50)]
            args = ["app.py", "--image", str(source), "--json"]

            with (
                patch("sys.argv", args),
                patch("app.load_face_detector", return_value=detector),
                patch.object(cv2, "imencode") as encode,
                redirect_stdout(StringIO()) as report,
            ):
                self.assertEqual(main(), 0)

            encode.assert_not_called()
            self.assertEqual(list(source.parent.iterdir()), [source])
            self.assertEqual(json.loads(report.getvalue()), {
                "output": None,
                "face_count": 1,
                "faces": [{"box": {"x": 20, "y": 30, "width": 50, "height": 50}}],
            })

    def test_photo_requires_output_when_json_is_omitted(self):
        args = ["app.py", "--image", "source.png"]
        with patch("sys.argv", args), redirect_stderr(StringIO()) as errors:
            with self.assertRaises(SystemExit) as exit_status:
                main()

        self.assertEqual(exit_status.exception.code, 2)
        self.assertIn("--image requires --output unless --json is set", errors.getvalue())

    def test_json_requires_photo_mode(self):
        with patch("sys.argv", ["app.py", "--json"]), redirect_stderr(StringIO()) as errors:
            with self.assertRaises(SystemExit) as exit_status:
                main()

        self.assertEqual(exit_status.exception.code, 2)
        self.assertIn("--json requires --image", errors.getvalue())


class FaceSizeTests(unittest.TestCase):
    def test_webcam_receives_requested_minimum_face_size(self):
        with patch("sys.argv", ["app.py", "--min-face-size", "80"]), patch("app.run_camera") as camera:
            self.assertEqual(main(), 0)

        camera.assert_called_once_with(
            0, None, min_mask_score=None, min_face_size=80, mirror=False, show_fps=False,
        )

    def test_rejects_nonpositive_minimum_face_size(self):
        with patch("sys.argv", ["app.py", "--min-face-size", "0"]), redirect_stderr(StringIO()) as errors:
            with self.assertRaises(SystemExit) as exit_status:
                main()

        self.assertEqual(exit_status.exception.code, 2)
        self.assertIn("--min-face-size must be a positive whole number", errors.getvalue())

    def test_skips_detection_when_minimum_exceeds_frame_size(self):
        detector = Mock()
        frame = np.zeros((60, 120, 3), dtype=np.uint8)

        self.assertEqual(mark_faces(frame, detector, min_face_size=80), 0)
        detector.detectMultiScale.assert_not_called()


class WebcamPreviewTests(unittest.TestCase):
    def test_displays_measured_processing_rate_after_first_sample(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        camera = Mock()
        camera.read.return_value = (True, frame)

        with (
            patch("sys.argv", ["app.py", "--show-fps"]),
            patch("app.load_face_detector"),
            patch("app.mark_faces"),
            patch("app.perf_counter", side_effect=[10, 10.5, 11.25]),
            patch.object(cv2, "VideoCapture", return_value=camera),
            patch.object(cv2, "imshow") as preview,
            patch.object(cv2, "waitKey", side_effect=[-1, ord("q")]),
            patch.object(cv2, "getWindowProperty", return_value=1),
            patch.object(cv2, "putText") as draw_text,
            patch.object(cv2, "destroyAllWindows"),
        ):
            self.assertEqual(main(), 0)

        self.assertEqual(preview.call_count, 2)
        self.assertEqual([call.args[1] for call in draw_text.call_args_list], ["FPS: 1.6", "FPS: 1.6"])
        camera.release.assert_called_once()

    def test_rejects_fps_overlay_in_photo_mode(self):
        args = ["app.py", "--image", "photo.png", "--json", "--show-fps"]
        with patch("sys.argv", args), redirect_stderr(StringIO()) as errors:
            with self.assertRaises(SystemExit) as exit_status:
                main()

        self.assertEqual(exit_status.exception.code, 2)
        self.assertIn("--show-fps is only available in webcam mode", errors.getvalue())

    def test_mirrors_frame_before_annotation_and_display(self):
        frame = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
        camera = Mock()
        camera.read.return_value = (True, frame)

        with (
            patch("sys.argv", ["app.py", "--mirror"]),
            patch("app.load_face_detector"),
            patch("app.mark_faces") as annotate,
            patch.object(cv2, "VideoCapture", return_value=camera),
            patch.object(cv2, "imshow") as preview,
            patch.object(cv2, "waitKey", return_value=ord("q")),
            patch.object(cv2, "destroyAllWindows"),
        ):
            self.assertEqual(main(), 0)

        np.testing.assert_array_equal(annotate.call_args.args[0], frame[:, ::-1])
        np.testing.assert_array_equal(preview.call_args.args[1], frame[:, ::-1])
        camera.release.assert_called_once()

    def test_rejects_mirror_in_photo_mode(self):
        args = ["app.py", "--image", "photo.png", "--json", "--mirror"]
        with patch("sys.argv", args), redirect_stderr(StringIO()) as errors:
            with self.assertRaises(SystemExit) as exit_status:
                main()

        self.assertEqual(exit_status.exception.code, 2)
        self.assertIn("--mirror is only available in webcam mode", errors.getvalue())


class MaskAnnotationTests(unittest.TestCase):
    def test_draws_labels_and_colors_for_both_predictions(self):
        frame = np.zeros((120, 180, 3), dtype=np.uint8)
        detector = Mock()
        detector.detectMultiScale.return_value = [(10, 40, 45, 50), (100, 40, 45, 50)]
        classifier = Mock()
        classifier.predict.side_effect = [("Mask", 0.94), ("No mask", 0.91)]

        with patch.object(cv2, "putText", wraps=cv2.putText) as draw_label:
            self.assertEqual(mark_faces(frame, detector, classifier), 2)

        self.assertEqual([call.args[1] for call in draw_label.call_args_list], ["Mask 94%", "No mask 91%"])
        self.assertEqual(tuple(frame[40, 10]), (0, 200, 0))
        self.assertEqual(tuple(frame[40, 100]), (0, 0, 255))

    def test_preprocesses_face_as_normalized_rgb_and_maps_model_scores(self):
        classifier = MaskClassifier.__new__(MaskClassifier)
        classifier.input_name = "face"
        classifier.session = Mock()
        classifier.session.run.return_value = [np.array([[0.25, 0.75]], dtype=np.float32)]
        face = np.full((30, 40, 3), (0, 128, 255), dtype=np.uint8)

        self.assertEqual(classifier.predict(face), ("No mask", 0.75))

        batch = classifier.session.run.call_args.args[1]["face"]
        self.assertEqual(batch.shape, (1, 224, 224, 3))
        self.assertEqual(batch.dtype, np.float32)
        np.testing.assert_allclose(batch[0, 0, 0], [1, 128 / 127.5 - 1, -1], atol=1e-6)

    def test_marks_scores_below_threshold_as_uncertain(self):
        frame = np.zeros((120, 250, 3), dtype=np.uint8)
        detector = Mock()
        detector.detectMultiScale.return_value = [(10, 40, 45, 50), (150, 40, 45, 50)]
        classifier = Mock()
        classifier.predict.side_effect = [("Mask", 0.74), ("No mask", 0.75)]

        with patch.object(cv2, "putText", wraps=cv2.putText) as draw_label:
            self.assertEqual(mark_faces(frame, detector, classifier, min_mask_score=0.75), 2)

        self.assertEqual([call.args[1] for call in draw_label.call_args_list], ["Uncertain 74%", "No mask 75%"])
        self.assertEqual(tuple(frame[40, 10]), (0, 165, 255))
        self.assertEqual(tuple(frame[40, 150]), (0, 0, 255))

    def test_rejects_invalid_scores_and_missing_model_argument(self):
        cases = [
            (["--mask-model", "model.onnx", "--min-mask-score", value], "must be between 0.5 and 1")
            for value in ("0.49", "1.01", "nan")
        ]
        cases.append((["--min-mask-score", "0.75"], "requires --mask-model"))
        for args, message in cases:
            with self.subTest(args=args), patch("sys.argv", ["app.py", *args]):
                errors = StringIO()
                with redirect_stderr(errors), self.assertRaises(SystemExit) as exit_status:
                    main()
                self.assertEqual(exit_status.exception.code, 2)
                self.assertIn(message, errors.getvalue())
