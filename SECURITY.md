# Security Policy

## Reporting a Vulnerability

如果您在 `llm-endpoint-auditor` 中发现安全问题（例如重定向凭证泄露、URL 校验绕过、报告注入或密钥脱敏遗漏），请通过本仓库的 **GitHub Security Advisories（私密漏洞报告）** 提交复现步骤与影响范围，切勿在公开 Issue 中直接披露未修复的利用细节。

## Security Guarantees & Boundaries

- 所有携带上游凭证的探测请求均**强制禁用 HTTP 3xx 自动重定向**，防止 API Key 泄露给第三方源或降级端点。
- 批量配置文件（`targets.json`）**只接受环境变量名（`api_key_env`）**，拒绝在配置文件中存放明文 `api_key` 或敏感认证请求头。
- 非本机回环（非 `127.0.0.1` / `localhost` / `::1`）的明文 `http://` 端点默认拒绝，需显式 `--allow-insecure-http`。
- 行为漂移检测（JSD）仅提供可复现的统计差异线索，**不构成闭源模型的密码学身份证明或法律结论**。
