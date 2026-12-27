import io
import unittest

import numpy as np
from PIL import Image

import app as neuro_app


def _make_image_bytes(fmt="PNG", size=(128, 128), exif_orientation=None):
    arr = np.random.default_rng(42).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    if exif_orientation is not None and fmt == "JPEG":
        exif = img.getexif()
        exif[274] = exif_orientation  # 274 = Orientation
        img.save(buf, format=fmt, exif=exif)
    else:
        img.save(buf, format=fmt)
    buf.seek(0)
    return buf


class TestNeuroScanApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        neuro_app.app.config["TESTING"] = True
        cls.client = neuro_app.app.test_client()

    def test_home_returns_200_and_clean_doctype(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.data.lstrip().startswith(b"<!doctype html>"))

    def test_health_endpoint(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["classes"], neuro_app.CLASSES)

    def test_predict_missing_file_returns_400(self):
        res = self.client.post("/predict", data={}, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 400)
        self.assertIn("error", res.get_json())

    def test_predict_invalid_file_returns_400(self):
        res = self.client.post(
            "/predict",
            data={"image": (io.BytesIO(b"not an image"), "bad.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("error", res.get_json())

    def test_predict_valid_png(self):
        buf = _make_image_bytes("PNG")
        res = self.client.post(
            "/predict",
            data={"image": (buf, "scan.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(set(data["scores"].keys()), set(neuro_app.CLASSES))
        self.assertAlmostEqual(sum(data["scores"].values()), 1.0, places=4)
        if not data["demo"]:
            self.assertIsInstance(data["ms"], int)
            if data["heatmap"] is not None:
                self.assertTrue(data["heatmap"].startswith("data:image/png;base64,"))

    def test_predict_exif_rotated_jpeg(self):
        buf = _make_image_bytes("JPEG", size=(100, 140), exif_orientation=6)
        res = self.client.post(
            "/predict",
            data={"image": (buf, "rotated.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(set(data["scores"].keys()), set(neuro_app.CLASSES))

    def test_predict_too_large_returns_413(self):
        big = io.BytesIO(b"0" * (5 * 1024 * 1024 + 100))
        res = self.client.post(
            "/predict",
            data={"image": (big, "huge.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 413)
        self.assertIn("error", res.get_json())


if __name__ == "__main__":
    unittest.main()
