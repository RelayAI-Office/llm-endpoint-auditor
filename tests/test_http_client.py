"""测试 HTTP 安全边界：原始前后空白拒绝、精确密钥脱敏、裸分隔符拦截与 URL 脱敏。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_endpoint_auditor.http_client import redact_text, redact_url, validate_base_url, validate_timeout


class HttpClientTestCase(unittest.TestCase):
    def test_validate_base_url_blocks_unsafe_inputs(self) -> None:
        self.assertEqual(validate_base_url("https://api.example.com/v1/"), "https://api.example.com/v1")
        self.assertEqual(validate_base_url("http://127.0.0.1:8080/v1"), "http://127.0.0.1:8080/v1")
        self.assertEqual(
            validate_base_url("http://intranet.internal/v1", allow_insecure_http=True),
            "http://intranet.internal/v1",
        )
        for bad in (
            "",
            " https://api.example.com/v1",
            "https://api.example.com/v1 ",
            "file:///etc/passwd",
            "https://user:pass@api.example.com/v1",
            "https://api.example.com/v1?",
            "https://api.example.com/v1#",
            "https://api.example.com/v1?key=secret",
            "https://api.example.com/v1#frag",
            "http://remote.example.com/v1",
            "https://api.example.com:0/v1",
            "https://api.example.com/v1\ninjected",
        ):
            with self.assertRaises(ValueError, msg=f"期望拦截 URL: {bad!r}"):
                validate_base_url(bad)

    def test_exact_secret_redaction_and_timeout(self) -> None:
        custom_secret = "my-custom-opaque-key-98765"
        raw = f"gateway echoed {custom_secret} and Bearer tok_secret_123 and sk-ant-abcdefghijklmnopqrst"
        redacted = redact_text(raw, secrets=[custom_secret])
        self.assertNotIn(custom_secret, redacted)
        self.assertNotIn("tok_secret_123", redacted)
        self.assertNotIn("sk-ant-abcdefghijklmnopqrst", redacted)

        self.assertEqual(redact_url("https://u:p@api.example.com/v1/path?key=abc#x"), "https://api.example.com/v1/path")
        self.assertEqual(
            redact_url("https://u:p@api.example.com/v1/secret-path?key=abc", include_path=False),
            "https://api.example.com",
        )

        for bad_t in (0.0, -5.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                validate_timeout(bad_t)


if __name__ == "__main__":
    unittest.main()
