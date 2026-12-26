import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from orderbench.__main__ import DATA, main
from orderbench.gemini import GeminiModel


def response(content):
    result = {
        "usageMetadata": {"promptTokenCount": 150, "totalTokenCount": 210},
        "candidates": [{
            "finishReason": "STOP",
            "content": {"parts": [{"thought": True, "text": "skip"}, {"text": content}]},
        }],
    }
    return io.BytesIO(json.dumps(result).encode())


@patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"})
class GeminiTests(unittest.TestCase):
    def test_project_key_fallback_and_environment_override(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            path.write_text('# local settings\nGEMINI_API_KEY = "local-test"\n')
            with patch("orderbench.gemini.ENV_FILE", path):
                self.assertEqual(GeminiModel(DATA / "catalogue.csv").key, "test-key")
                with patch.dict("os.environ", GEMINI_API_KEY=""):
                    self.assertEqual(GeminiModel(DATA / "catalogue.csv").key, "local-test")
                    path.unlink()
                    with patch("sys.stdin.isatty", return_value=True):
                        with self.assertRaisesRegex(ValueError, "Set GEMINI_API_KEY"):
                            GeminiModel(DATA / "catalogue.csv").authenticate()

    @patch("orderbench.gemini.time.sleep")
    @patch("orderbench.gemini.urlopen")
    def test_timeout_retries_same_request_and_stops_after_three(self, send, sleep):
        model = GeminiModel(DATA / "catalogue.csv")
        failed_read = io.BytesIO()
        failed_read.read = unittest.mock.Mock(side_effect=TimeoutError())
        send.side_effect = [failed_read, URLError(TimeoutError()), response('{"0": {}}')]
        with redirect_stderr(io.StringIO()):
            answer, _ = model({"0": "4 each M8 nuts"})
            self.assertEqual(answer, {"0": {}})
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [5, 10])
            self.assertEqual(send.call_args_list, [send.call_args] * 3)
            send.reset_mock()
            send.side_effect = TimeoutError()
            with self.assertRaisesRegex(ValueError, "3 attempts"):
                model({"0": "4 each M8 nuts"})
            self.assertEqual(send.call_count, 3)

    @patch("orderbench.gemini.urlopen")
    def test_native_json_and_usage(self, send):
        model = GeminiModel(DATA / "catalogue.csv", input_rate=1, output_rate=2)
        send.return_value = response("bad JSON")
        answer, spend = model({"0": "4 each M8 nuts"})
        self.assertEqual(answer, {})
        self.assertAlmostEqual(spend, 0.00027)
        request = send.call_args.args[0]
        self.assertIn("gemini-3.1-flash-lite:generateContent", request.full_url)
        self.assertNotIn("test-key", request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")
        self.assertEqual(json.loads(request.data)["generationConfig"]["responseMimeType"], "application/json")

    @patch("orderbench.gemini.urlopen")
    def test_resume_after_quota_and_regenerate_report_offline(self, send):
        def simulate(request, timeout):
            if send.call_count == 3:
                raise HTTPError(request.full_url, 429, "quota", {}, None)
            payload = json.loads(request.data)
            lines = json.loads(payload["contents"][0]["parts"][0]["text"])
            return response(json.dumps({key: {"review_reason": "Uncertain"} for key in lines}))

        send.side_effect = simulate
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            args = ["orderbench", "experiment", "--run-dir", folder, "--interval", "0"]
            errors = io.StringIO()
            with patch("sys.argv", args), redirect_stdout(io.StringIO()), redirect_stderr(errors):
                with self.assertRaises(SystemExit):
                    main()
                self.assertIn("Quota reached", errors.getvalue())
                self.assertFalse((directory / "comparison.json").exists())
                main()
                report = json.loads((directory / "comparison.json").read_text())
                self.assertEqual(report["results"]["llm"]["input_tokens"], 1800)
                self.assertEqual(report["results"]["hybrid"]["output_tokens"], 240)
                self.assertEqual(report["results"]["llm"]["required_reviews_routed_correctly"], 4)
                self.assertEqual(send.call_count, 17)
                timings = directory / "times.csv"
                timings.write_text("task,seconds\nmanual,120\napproval,30\nreview,90\ncorrection,600\n")
                args.extend(["--timings", str(timings)])
                main()
                self.assertIn("CSV sample means", (directory / "report.md").read_text())
                self.assertEqual(send.call_count, 17)
                for file in directory.iterdir():
                    self.assertNotIn("test-key", file.read_text())
                args.extend(["--model", "different"])
                with self.assertRaises(SystemExit):
                    main()
                self.assertIn("inputs changed", errors.getvalue())
