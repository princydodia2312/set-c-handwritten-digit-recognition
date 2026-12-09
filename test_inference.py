import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api import app

ROOT = Path(__file__).resolve().parent
EXAMPLE = ROOT / "artifacts" / "example.json"


class InferenceTests(unittest.TestCase):
    def test_cli_and_api_agree_on_saved_model(self):
        run = subprocess.run(
            [sys.executable, str(ROOT / "predict.py"), str(EXAMPLE)],
            check=True, capture_output=True, text=True,
        )
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json(), {"status": "ready"})
            response = client.post("/predict", json=json.loads(EXAMPLE.read_text()))

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result, json.loads(run.stdout))
        self.assertEqual(result["digit"], 3)
        probabilities = result["probabilities"]
        self.assertEqual(set(probabilities), {str(i) for i in range(10)})
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)

    def test_api_rejects_invalid_input(self):
        with TestClient(app) as client:
            for bad_value in (-1, 17, "5", True, None):
                with self.subTest(bad_value=bad_value):
                    pixels = [[0] * 8 for _ in range(8)]
                    pixels[0][0] = bad_value
                    self.assertEqual(client.post("/predict", json=pixels).status_code, 422)
            self.assertEqual(client.post("/predict", json=[[0] * 8] * 7).status_code, 422)
            self.assertEqual(client.post("/predict", json=[[0] * 7] * 8).status_code, 422)

    def test_cli_reports_invalid_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text("[[0]]", encoding="utf-8")
            run = subprocess.run(
                [sys.executable, str(ROOT / "predict.py"), str(path)],
                capture_output=True, text=True,
            )
        self.assertEqual(run.returncode, 2)
        self.assertIn("Expected an 8 x 8 JSON matrix", run.stderr)


if __name__ == "__main__":
    unittest.main()
