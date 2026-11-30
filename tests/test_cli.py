"""测试 CLI 子命令退出码与 JSON 输出契约。"""

from __future__ import annotations

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_endpoint_auditor.cli import main


class CliTestCase(unittest.TestCase):
    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_probes_listing_and_invalid_url_exit_code(self) -> None:
        code, out, _ = self._run(["probes", "--json"])
        self.assertEqual(code, 0)
        items = json.loads(out)
        ids = {i["id"] for i in items}
        self.assertIn("tool_calling", ids)
        self.assertIn("stream_integrity", ids)

        code2, _, err2 = self._run(
            [
                "audit",
                "--base-url",
                "http://remote.example.com/v1",
                "--model",
                "m1",
                "--api-key",
                "sk-123",
            ]
        )
        self.assertEqual(code2, 2)
        self.assertIn("http://", err2)


if __name__ == "__main__":
    unittest.main()
