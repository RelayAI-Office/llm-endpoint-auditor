"""安全 HTTP 客户端与 URL/精确凭证脱敏工具。

安全边界：
- 强制禁止任何 HTTP 3xx 自动重定向；
- 本机回环明文 http:// 强制绕过系统 HTTP 代理（ProxyHandler({})），防止凭证经代理外泄；
- 严格拒绝原始 URL 的前后空白、控制字符、userinfo、裸 query/fragment 与非本机明文 http://；
- 支持基于本次真实凭证集合的精确脱敏（含 URL 编码形式）+ 正则脱敏。
"""

from __future__ import annotations

import math
import re
import urllib.error
import urllib.request
from typing import Iterable, Optional
from urllib.parse import quote, urlparse, urlunparse

MAX_RESPONSE_BYTES = 4 * 1024 * 1024  # 4MB 单次响应体上限
MAX_SSE_LINE_BYTES = 256 * 1024       # 256KB 单行 SSE 保护上限

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_BEARER_RE = re.compile(r"(?i)(Bearer\s+)\S+")
_SK_RE = re.compile(r"\bsk-(?:ant-|proj-|live-|svcacct-)?[A-Za-z0-9_-]{12,}\b")
_GOOGLE_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")
_QUERY_KEY_RE = re.compile(r"(?i)([?&](?:key|api_key|token)=)[^&\s]+")


class RedirectBlockedError(RuntimeError):
    """遇到 3xx 重定向时抛出，阻止携带凭证的探测请求被转发。"""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(
            f"安全策略已拒绝自动跟随 HTTP {status_code} 重定向（防止上游 API Key 泄露至异源或降级端点）"
        )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise RedirectBlockedError(code)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())
# 本机回环专用 Opener：同时禁代理与禁重定向，防止明文回环请求被系统 HTTP_PROXY 劫持
_LOOPBACK_DIRECT_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler(),
)


def redact_text(text: str, *, secrets: Optional[Iterable[str]] = None) -> str:
    """精确脱敏本次运行使用的凭证值（含 URL 编码变体）并叠加通用密钥正则脱敏。"""
    cleaned = str(text or "")
    if secrets:
        for secret in secrets:
            if not secret:
                continue
            cleaned = cleaned.replace(secret, "[REDACTED_SECRET]")
            encoded = quote(secret, safe="")
            if encoded and encoded != secret:
                cleaned = cleaned.replace(encoded, "[REDACTED_SECRET]")
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _SK_RE.sub("sk-[REDACTED]", cleaned)
    cleaned = _GOOGLE_KEY_RE.sub("AIza[REDACTED]", cleaned)
    cleaned = _QUERY_KEY_RE.sub(r"\1[REDACTED]", cleaned)
    return cleaned


def redact_url(url: str, *, include_path: bool = True) -> str:
    """脱敏用于报告或基线展示的 URL（默认去除 userinfo、query 和 fragment；基线可省略路径）。"""
    try:
        parsed = urlparse(url or "")
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        try:
            port = parsed.port
        except ValueError:
            port = None
        netloc = f"{host}:{port}" if port is not None else host
        path = parsed.path if include_path else ""
        return urlunparse((parsed.scheme, netloc, path, "", "", ""))
    except Exception:
        return "<invalid-url>"


def validate_base_url(url: str, *, allow_insecure_http: bool = False) -> str:
    """严格校验并规范化端点 Base URL（不预先 strip 吞掉非法前后空白/控制字符）。"""
    if not isinstance(url, str) or not url:
        raise ValueError("非法 Base URL：不能为空")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise ValueError("非法 Base URL：不得包含任何空白或控制字符")
    if "?" in url or "#" in url or ";" in url:
        raise ValueError("非法 Base URL：禁止包含 query (?)、params (;) 或 fragment (#)")

    try:
        parsed = urlparse(url)
    except ValueError as exc:
        raise ValueError(f"非法 Base URL 格式：{exc}") from exc

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"不支持的 URL 协议 '{parsed.scheme}'：仅允许 https://（或受控 http://）")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("非法 Base URL：禁止包含 username/password")

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise ValueError("非法 Base URL：缺少合法主机名")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"非法端口：{exc}") from exc

    if port is not None and port <= 0:
        raise ValueError(f"非法端口：{port}")

    if scheme == "http" and not allow_insecure_http and hostname not in _LOCAL_HOSTS:
        raise ValueError(
            "安全拒绝非本机明文 http:// 端点（防止 API Key 明文传输）；"
            "若确为受控内网测试环境，请显式传入 --allow-insecure-http"
        )

    host_part = f"[{hostname}]" if ":" in hostname else hostname
    netloc = f"{host_part}:{port}" if port is not None else host_part
    return urlunparse((scheme, netloc, parsed.path.rstrip("/"), "", "", ""))


def validate_timeout(timeout: float) -> float:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout 必须为正有限数值")
    return float(timeout)


def open_no_redirect(req: urllib.request.Request, timeout: float):
    """使用禁止重定向的 Opener 发起请求；明文回环目标自动绕过系统代理。"""
    validate_timeout(timeout)
    parsed = urlparse(req.full_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() == "http" and host in _LOCAL_HOSTS:
        return _LOOPBACK_DIRECT_OPENER.open(req, timeout=timeout)
    return _NO_REDIRECT_OPENER.open(req, timeout=timeout)


def safe_read_http_error(
    exc: urllib.error.HTTPError,
    *,
    secrets: Optional[Iterable[str]] = None,
    limit: int = 512,
) -> str:
    """安全读取并精确脱敏 HTTP 错误体，显式关闭底层连接。"""
    try:
        raw = exc.read(limit)
        if not raw:
            return ""
        text = raw.decode("utf-8", errors="replace").strip()
        return redact_text(text, secrets=secrets)[:240]
    except Exception:
        return ""
    finally:
        try:
            exc.close()
        except Exception:
            pass
