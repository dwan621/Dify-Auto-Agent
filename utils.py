import json
import os
import re
import uuid
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import json_repair

ARTIFACT_DIR: str = ""  # set by app.py during startup

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PLANNING_MODE = "llm_v2"
PROMPT_VERSION = "v2.1"
SCHEMA_VERSION = "wf-spec.v2"
MAX_NODE_LIMIT = 24
DEFAULT_ALLOW_AUTOFIX_IFELSE = False
DEFAULT_ALLOW_AUTOWRAP_FAIL_BRANCH = False
DEFAULT_MAX_FAIL_BRANCH_NODES = 2
SUPPORTED_STEP_TYPES = {
    "start",
    "llm",
    "ifelse",
    "template",
    "answer",
    "code",
    "knowledge_retrieval",
    "tool",
    "parameter_extract",
    "variable_aggregator",
    "iteration",
    "loop",
}
SAFE_TOOL_HOSTS = {
    "httpbin.org",
    "api.github.com",
    "example.com",
}
CODE_TEMPLATE_LIBRARY = {
    "clean_text": (
        "import re\n\n"
        "def main(input_text: str) -> dict:\n"
        "    text = re.sub(r\"\\s+\", \" \", (input_text or \"\")).strip()\n"
        "    return {\"result\": text}\n"
    ),
    "parse_json": (
        "import json\n\n"
        "def main(input_text: str) -> dict:\n"
        "    data = json.loads(input_text)\n"
        "    return {\"result\": json.dumps(data, ensure_ascii=False, indent=2)}\n"
    ),
    "format_markdown": (
        "def main(title: str, body: str) -> dict:\n"
        "    title = (title or \"结果\").strip() or \"结果\"\n"
        "    body = (body or \"\").strip()\n"
        "    return {\"result\": f\"# {title}\\n\\n{body}\"}\n"
    ),
}

RUNTIME_METRICS = {
    "analyze_total": 0,
    "analyze_success": 0,
    "analyze_fail": 0,
    "generate_total": 0,
    "generate_success": 0,
    "generate_fail": 0,
    "compile_success": 0,
    "compile_fail": 0,
    "dify_import_success": 0,
    "dify_import_fail": 0,
    "analyze_latency_ms": [],
    "generate_latency_ms": [],
    "compile_latency_ms": [],
    "import_latency_ms": [],
    "non_llm_node_ratios": [],
    "spec_autofix_total": 0,
    "spec_autofix_ifelse_edges": 0,
    "spec_autofix_fail_branch_wraps": 0,
    "spec_autofix_aggregators": 0,
}

# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def _strip_json_code_fence(content: str) -> str:
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
    return text


def _safe_json_load(content: str) -> Any:
    text = _strip_json_code_fence(content)
    try:
        return json_repair.loads(text)
    except Exception:
        match = re.search(r"\{[\s\S]*\}|\[[\s\S]*\]", text)
        if not match:
            raise
        return json_repair.loads(match.group(0))

def _safe_json_load_dict(content: str) -> dict:
    data = _safe_json_load(content)
    if isinstance(data, dict):
        return data
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                return item
    text = _strip_json_code_fence(content)
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        obj = json_repair.loads(match.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError("模型未返回对象结构")

# ---------------------------------------------------------------------------
# URL / header safety
# ---------------------------------------------------------------------------

def _tool_url_is_safe(url: str) -> bool:
    if not isinstance(url, str) or not url:
        return False
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.netloc or "").split(":")[0].lower()
    return host in SAFE_TOOL_HOSTS


def _tool_headers_are_safe(headers: Any) -> bool:
    if headers is None:
        return True
    blocked_keys = {"authorization", "cookie", "x-api-key", "proxy-authorization"}
    if isinstance(headers, dict):
        for k in headers.keys():
            if str(k).strip().lower() in blocked_keys:
                return False
        return True
    if isinstance(headers, str):
        for line in headers.splitlines():
            if ":" not in line:
                continue
            key = line.split(":", 1)[0].strip().lower()
            if key in blocked_keys:
                return False
        return True
    return False

# ---------------------------------------------------------------------------
# IDs, artifacts, metrics, logging
# ---------------------------------------------------------------------------

def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _save_artifact(payload: dict) -> str:
    artifact_id = f"art_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    path = os.path.join(ARTIFACT_DIR, f"{artifact_id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return artifact_id


def _record_analyze_metrics(success: bool, latency_ms: float, selected_validation: dict | None):
    RUNTIME_METRICS["analyze_total"] += 1
    if success:
        RUNTIME_METRICS["analyze_success"] += 1
    else:
        RUNTIME_METRICS["analyze_fail"] += 1
    RUNTIME_METRICS["analyze_latency_ms"].append(latency_ms)
    if selected_validation and selected_validation.get("stats"):
        ratio = selected_validation["stats"].get("non_llm_node_ratio")
        if isinstance(ratio, (int, float)):
            RUNTIME_METRICS["non_llm_node_ratios"].append(float(ratio))


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(len(ordered) * 0.95)) - 1)
    return round(ordered[max(0, idx)], 2)


def log_event(event: str, trace_id: str, **kwargs):
    payload = {
        "ts": datetime.now().isoformat(),
        "event": event,
        "trace_id": trace_id,
        **kwargs,
    }
    print(json.dumps(payload, ensure_ascii=False))
