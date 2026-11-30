# llm-endpoint-auditor

**零第三方依赖**的多协议 LLM 端点协议一致性、流式性能（TTFT / P50 / P95）、用量完整性与行为漂移巡检 CLI。

支持 **OpenAI Chat Completions / OpenAI Responses / Anthropic Messages / Gemini GenerateContent** 四种主流协议，帮助你快速验证任意官方接口、自建网关或中转站：

- `system` 角色前缀指令是否被保留；
- 严格 JSON 输出（无额外键、无重复键、无 `NaN`/围栏）与非流式结构化 `tool_calls` 是否生效；
- 流式 SSE 是否按各协议严格终态完成（Chat `[DONE]`、Responses `response.completed`、Anthropic `message_stop`、Gemini `finishReason=STOP`）且序列完整；
- 约 4KB 上下文中间随机 Canary 能否精简召回；
- 分工作负载的流式 **TTFT（首个非思考可见正文延迟）**、流式性能总耗时 **P50 / P95（标准 R-7 线性插值）**、请求可用率与 Token Usage 返回覆盖率；
- 跨时段封闭词表行为分布漂移监测（按完整必需题集对齐的 Jensen-Shannon Divergence）。

> **清晰边界声明**：本工具定位为**协议一致性、性能稳定性与行为漂移巡检**。所有指标均分项呈现，**不宣称提供闭源模型的密码学真伪证明**。

---

## 快速安装

要求 Python 3.10+，**无第三方依赖**：

```bash
git clone https://github.com/RelayAI-Office/llm-endpoint-auditor.git
cd llm-endpoint-auditor
pip install .
```

安装后可使用 `llm-endpoint-auditor`、`lea` 或 `python -m llm_endpoint_auditor`。

---

## 快速上手

### 1. 查看内置探针清单

```bash
lea probes
```

### 2. 审计单个端点（支持 4 种协议）

推荐使用环境变量静默加载 API Key（`--api-key` 仅适合本地临时调试，可能暴露在进程参数或 Shell 历史中）：

```bash
# Bash / Zsh
read -rsp "API Key: " OPENAI_API_KEY && echo && export OPENAI_API_KEY

# PowerShell
# $env:OPENAI_API_KEY = Read-Host -MaskInput "API Key"

# OpenAI Chat Completions（推理模型可加 --max-tokens-param max_completion_tokens --no-temperature）
lea audit \
  --protocol openai_chat \
  --base-url https://api.example.com/v1 \
  --model gpt-4.1-mini \
  --perf-runs 5 \
  --html audit-report.html \
  --markdown audit-report.md

# Anthropic Messages 端点
lea audit \
  --protocol anthropic_messages \
  --base-url https://api.anthropic.com \
  --api-key-env ANTHROPIC_API_KEY \
  --model claude-sonnet-4-6

# Gemini GenerateContent 端点（使用 x-goog-api-key 请求头，绝不将密钥拼入 URL）
lea audit \
  --protocol gemini_generate \
  --base-url https://generativelanguage.googleapis.com \
  --api-key-env GEMINI_API_KEY \
  --model gemini-2.5-flash
```

### 3. 多端点横向 Benchmark（强安全凭证-主机绑定）

参考 [examples/targets.example.json](./examples/targets.example.json) 编写配置文件。为防止不可信配置在 CI 环境中将任意进程环境变量外发给未授权主机，`bench` 强制要求通过可信命令行 `--bind-env ENV_NAME=hostname`（或 `LEA_CREDENTIAL_BINDINGS`）显式授权每个凭证允许发送的目标主机：

```bash
lea bench \
  --targets ./examples/targets.example.json \
  --bind-env GATEWAY_A_API_KEY=api.example.com \
  --bind-env OPENAI_API_KEY=api.openai.com \
  --bind-env ANTHROPIC_API_KEY=api.anthropic.com \
  --bind-env GEMINI_API_KEY=generativelanguage.googleapis.com \
  --perf-runs 5 \
  --strict \
  --html bench-report.html \
  --json
```

### 4. 跨时段行为漂移基线对比（封闭词表 + JSD）

```bash
# 1) 采集并保存封闭词表基线（不含 API Key、不含 URL 路径、不存任意模型原文）
lea baseline-save \
  --protocol openai_chat \
  --base-url https://api.example.com/v1 \
  --model gpt-4.1-mini \
  --samples 10 \
  --output ./ref.baseline.json

# 2) 后续巡检比对完整题集行为分布漂移（缺题或低样本一律返回 INSUFFICIENT_EVIDENCE）
lea baseline-diff \
  --protocol openai_chat \
  --base-url https://api.example.com/v1 \
  --model gpt-4.1-mini \
  --baseline ./ref.baseline.json \
  --samples 10
```

---

## 安全与统计口径保证

1. **凭证-主机显式授权绑定**：`bench` 拒绝配置文件中的明文凭证、敏感请求头及未授权主机绑定；所有探测禁用 HTTP 3xx 自动重定向；本机回环明文 `http://` 自动绕过系统 HTTP 代理。
2. **精确脱敏与默认不落盘原始正文**：所有报告、错误与日志均用本次实际凭证值精确替换脱敏；默认不导出原始响应正文（需显式 `--include-preview`）；基线文件仅记录封闭词表类别计数。
3. **严格协议终态与分工作负载延迟**：四协议各自校验协议级完成信号（Chat `[DONE]`、Responses `completed`、Anthropic `message_stop`、Gemini `STOP` 并隔离 `thought=true`）；延迟按流式性能与能力探针独立统计，评级使用精确整数计数。
4. **防注入报告输出**：HTML 全量 `html.escape` + 严格 CSP 头；Markdown 表格转义所有链接/图片/HTML 标记，失败诊断全部封装在动态长度代码围栏内。

---

## 关于发起方

本项目由 **[RelayAI](https://www.relayai.com.cn)** 开源维护，中立适用于任何 OpenAI / Anthropic / Gemini 兼容端点。

## 本地测试

```bash
python -m unittest discover -s tests -v
```

## License

[MIT](./LICENSE)
