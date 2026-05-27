from flask import Flask, render_template, request, jsonify, send_from_directory, Response
import os
import re
import json
import yaml
import time
import statistics
from datetime import datetime
from dotenv import load_dotenv
import requests
import copy
import uuid
from typing import Any

from utils import (
    MAX_NODE_LIMIT, PLANNING_MODE, PROMPT_VERSION, SCHEMA_VERSION,
    DEFAULT_ALLOW_AUTOFIX_IFELSE, DEFAULT_ALLOW_AUTOWRAP_FAIL_BRANCH,
    DEFAULT_MAX_FAIL_BRANCH_NODES, SAFE_TOOL_HOSTS, CODE_TEMPLATE_LIBRARY,
    SUPPORTED_STEP_TYPES, RUNTIME_METRICS,
    _strip_json_code_fence, _safe_json_load, _safe_json_load_dict,
    _tool_url_is_safe, _tool_headers_are_safe,
    _new_id, _save_artifact, _record_analyze_metrics, _p95, log_event,
)
import utils

from spec_validation import validate_workflow_spec_v2

from spec_normalization import (
    deterministic_fix_workflow_spec_v2,
    normalize_workflow_spec_v2,
    _pick_default_target_id,
)

from spec_analysis import analyze_with_llm_v2, llm_repair_workflow_spec_v2
from legacy import (
    apply_user_config_to_spec, validate_workflow_spec,
    build_preview_from_spec, schema_self_check,
    build_formatting_prompt, build_output_template,
)

from llm_client import (
    DEEPSEEK_API_KEY, DEEPSEEK_MODEL,
    FALLBACK_API_KEY,
    DIFY_API_URL, DIFY_API_KEY, DIFY_CONSOLE_URL,
    MODEL_RUNTIME,
    _refresh_model_runtime,
    _model_required_error_payload, model_ready, call_llm_chat,
    test_deepseek_connection, get_proxy_env_snapshot, get_asset_version,
    _has_broken_local_proxy,
    deepseek_client,
)

# 2. app / client / 全局变量
app = Flask(__name__)

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YAML_TEMPLATE_DIR = os.path.join(BASE_DIR, "yaml_templates")
GENERATED_DIR = os.path.join(BASE_DIR, "generated")
ARTIFACT_DIR = os.path.join(GENERATED_DIR, "artifacts")
os.makedirs(GENERATED_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)
utils.ARTIFACT_DIR = ARTIFACT_DIR

def _get_step_type_map(steps: list) -> dict:
    return {step.get("id"): step.get("type") for step in steps}


@app.route("/test-deepseek")
def test_deepseek():
    result = test_deepseek_connection()
    return jsonify({"result": result})


@app.route("/")
def index():
    return render_template("index.html", asset_version=get_asset_version())


@app.route("/favicon.ico")
def favicon():
    static_dir = os.path.join(app.root_path, "static")
    if os.path.exists(os.path.join(static_dir, "favicon.ico")):
        return send_from_directory(static_dir, "favicon.ico", mimetype="image/vnd.microsoft.icon")
    return Response(status=204)


@app.route("/health", methods=["GET"])
def health():
    _refresh_model_runtime(force=True)
    return jsonify({
        "deepseek_key_present": bool(DEEPSEEK_API_KEY),
        "deepseek_status": test_deepseek_connection(),
        "fallback_key_present": bool(FALLBACK_API_KEY),
        "model_ready": MODEL_RUNTIME.get("model_ready", False),
        "active_provider": MODEL_RUNTIME.get("active_provider"),
        "active_model": MODEL_RUNTIME.get("active_model"),
        "provider_status": MODEL_RUNTIME.get("provider_status", {}),
        "schema_ok": schema_self_check(),
        "import_ready": bool(DIFY_API_URL and DIFY_API_KEY),
        "broken_proxy_detected": _has_broken_local_proxy(),
        "proxy_env": get_proxy_env_snapshot(),
        "generated_dir_writable": os.access(GENERATED_DIR, os.W_OK),
        "planning_mode": PLANNING_MODE,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
    })


@app.route("/metrics", methods=["GET"])
def metrics():
    analyze_total = max(1, RUNTIME_METRICS["analyze_total"])
    compile_total = max(1, RUNTIME_METRICS["compile_success"] + RUNTIME_METRICS["compile_fail"])
    generate_total = max(1, RUNTIME_METRICS["generate_total"])
    import_total = max(1, RUNTIME_METRICS["dify_import_success"] + RUNTIME_METRICS["dify_import_fail"])
    non_llm_avg = (
        statistics.mean(RUNTIME_METRICS["non_llm_node_ratios"])
        if RUNTIME_METRICS["non_llm_node_ratios"]
        else 0.0
    )
    lines = [
        "# HELP auto_agent_analyze_total Total analyze requests",
        "# TYPE auto_agent_analyze_total counter",
        f"auto_agent_analyze_total {RUNTIME_METRICS['analyze_total']}",
        "# HELP auto_agent_analyze_success_total Successful analyze requests",
        "# TYPE auto_agent_analyze_success_total counter",
        f"auto_agent_analyze_success_total {RUNTIME_METRICS['analyze_success']}",
        "# HELP auto_agent_analyze_success_rate Analyze success rate",
        "# TYPE auto_agent_analyze_success_rate gauge",
        f"auto_agent_analyze_success_rate {RUNTIME_METRICS['analyze_success'] / analyze_total}",
        "# HELP auto_agent_spec_validation_pass_rate Analyze validation pass rate",
        "# TYPE auto_agent_spec_validation_pass_rate gauge",
        f"auto_agent_spec_validation_pass_rate {RUNTIME_METRICS['analyze_success'] / analyze_total}",
        "# HELP auto_agent_generate_success_rate Generate success rate",
        "# TYPE auto_agent_generate_success_rate gauge",
        f"auto_agent_generate_success_rate {RUNTIME_METRICS['generate_success'] / generate_total}",
        "# HELP auto_agent_compile_success_rate Compile success rate",
        "# TYPE auto_agent_compile_success_rate gauge",
        f"auto_agent_compile_success_rate {RUNTIME_METRICS['compile_success'] / compile_total}",
        "# HELP auto_agent_dify_import_success_rate Dify import success rate",
        "# TYPE auto_agent_dify_import_success_rate gauge",
        f"auto_agent_dify_import_success_rate {RUNTIME_METRICS['dify_import_success'] / import_total}",
        "# HELP auto_agent_non_llm_node_rate Average non-llm node ratio",
        "# TYPE auto_agent_non_llm_node_rate gauge",
        f"auto_agent_non_llm_node_rate {round(non_llm_avg, 4)}",
        "# HELP auto_agent_spec_autofix_total Total autofix actions in normalization",
        "# TYPE auto_agent_spec_autofix_total counter",
        f"auto_agent_spec_autofix_total {RUNTIME_METRICS['spec_autofix_total']}",
        "# HELP auto_agent_spec_autofix_ifelse_edges Total autofixed ifelse branch edges",
        "# TYPE auto_agent_spec_autofix_ifelse_edges counter",
        f"auto_agent_spec_autofix_ifelse_edges {RUNTIME_METRICS['spec_autofix_ifelse_edges']}",
        "# HELP auto_agent_spec_autofix_fail_branch_wraps Total autofixed fail-branch wrappers",
        "# TYPE auto_agent_spec_autofix_fail_branch_wraps counter",
        f"auto_agent_spec_autofix_fail_branch_wraps {RUNTIME_METRICS['spec_autofix_fail_branch_wraps']}",
        "# HELP auto_agent_spec_autofix_aggregators Total inserted aggregator autofixes",
        "# TYPE auto_agent_spec_autofix_aggregators counter",
        f"auto_agent_spec_autofix_aggregators {RUNTIME_METRICS['spec_autofix_aggregators']}",
        "# HELP auto_agent_p95_analyze_latency_ms P95 analyze latency in ms",
        "# TYPE auto_agent_p95_analyze_latency_ms gauge",
        f"auto_agent_p95_analyze_latency_ms {_p95(RUNTIME_METRICS['analyze_latency_ms'])}",
        "# HELP auto_agent_p95_generate_latency_ms P95 generate latency in ms",
        "# TYPE auto_agent_p95_generate_latency_ms gauge",
        f"auto_agent_p95_generate_latency_ms {_p95(RUNTIME_METRICS['generate_latency_ms'])}",
        "# HELP auto_agent_p95_compile_latency_ms P95 compile latency in ms",
        "# TYPE auto_agent_p95_compile_latency_ms gauge",
        f"auto_agent_p95_compile_latency_ms {_p95(RUNTIME_METRICS['compile_latency_ms'])}",
        "# HELP auto_agent_p95_import_latency_ms P95 import latency in ms",
        "# TYPE auto_agent_p95_import_latency_ms gauge",
        f"auto_agent_p95_import_latency_ms {_p95(RUNTIME_METRICS['import_latency_ms'])}",
    ]
    return Response("\n".join(lines) + "\n", mimetype="text/plain; version=0.0.4")


@app.route("/validate_spec", methods=["POST"])
def validate_spec_endpoint():
    data = request.get_json() or {}
    spec = data.get("workflow_spec")
    validation = validate_workflow_spec_v2(spec, MAX_NODE_LIMIT)
    return jsonify(validation)


@app.route("/repair_spec", methods=["POST"])
def repair_spec_endpoint():
    data = request.get_json() or {}
    spec = data.get("workflow_spec")
    requirement = data.get("requirement", {})
    if not isinstance(spec, dict):
        return jsonify({"error": "workflow_spec 必须是对象"}), 400

    fixed, fix_warnings = deterministic_fix_workflow_spec_v2(spec)
    validation = validate_workflow_spec_v2(fixed, MAX_NODE_LIMIT)
    repair_rounds = 0
    llm_warnings = []

    if not validation["ok"]:
        if not model_ready():
            return jsonify({
                "error": "spec 需要模型修复，但当前无可用模型",
                "code": "MODEL_UNAVAILABLE",
                "workflow_spec": fixed,
                "validation": validation,
                "fix_warnings": fix_warnings,
                "provider_status": MODEL_RUNTIME.get("provider_status", {}),
            }), 503
        for _ in range(2):
            repaired = llm_repair_workflow_spec_v2(fixed, validation["errors"], requirement if isinstance(requirement, dict) else {})
            fixed, more_fix = deterministic_fix_workflow_spec_v2(repaired)
            llm_warnings.extend(more_fix)
            validation = validate_workflow_spec_v2(fixed, MAX_NODE_LIMIT)
            repair_rounds += 1
            if validation["ok"]:
                break

    fixed.setdefault("meta", {})
    fixed["meta"].update({
        "planning_mode": PLANNING_MODE,
        "schema_version": SCHEMA_VERSION,
        "repair_rounds": repair_rounds,
    })

    return jsonify({
        "workflow_spec": fixed,
        "validation": validation,
        "fix_warnings": fix_warnings + llm_warnings,
        "repair_rounds": repair_rounds,
    })


@app.route("/artifact/<artifact_id>", methods=["GET"])
def get_artifact(artifact_id):
    filename = f"{artifact_id}.json"
    path = os.path.join(ARTIFACT_DIR, filename)
    if not os.path.exists(path):
        return jsonify({"error": "artifact 不存在"}), 404
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return jsonify(payload)


@app.route("/template/complex_demo", methods=["GET"])
def get_complex_demo_template():
    path = os.path.join(YAML_TEMPLATE_DIR, "complex_demo.yml")
    if not os.path.exists(path):
        return jsonify({"error": "complex_demo.yml 不存在"}), 404
    with open(path, "r", encoding="utf-8") as f:
        parsed = yaml.safe_load(f) or {}
    workflow_spec = parsed.get("workflow_spec") if isinstance(parsed, dict) else None
    if not isinstance(workflow_spec, dict):
        return jsonify({"error": "complex_demo.yml 缺少 workflow_spec"}), 500
    validation = validate_workflow_spec_v2(workflow_spec, MAX_NODE_LIMIT)
    return jsonify({
        "workflow_spec": workflow_spec,
        "validation": validation,
        "code_examples": sorted(list(CODE_TEMPLATE_LIBRARY.keys())),
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    started = time.time()
    trace_id = request.headers.get("X-Trace-Id") or f"trace_{uuid.uuid4().hex[:10]}"
    data = request.get_json() or {}
    user_input = data.get("user_input", "").strip()

    if not user_input:
        return jsonify({"error": "请输入工作流需求描述", "trace_id": trace_id}), 400
    if not model_ready():
        _record_analyze_metrics(False, (time.time() - started) * 1000, None)
        payload = _model_required_error_payload()
        payload["trace_id"] = trace_id
        log_event("analyze.blocked", trace_id, reason="model_unavailable")
        return jsonify(payload), 503

    try:
        log_event("analyze.start", trace_id, input_length=len(user_input))
        planning = analyze_with_llm_v2(user_input)
        requirement = planning["requirement"]
        spec = planning["selected_spec"]
        selected_validation = planning["selected_validation"]

        ok, err = validate_workflow_spec(spec)
        if not ok:
            _record_analyze_metrics(False, (time.time() - started) * 1000, selected_validation)
            log_event("analyze.invalid_spec", trace_id, error=err)
            return jsonify({"error": f"工作流结构无效：{err}", "trace_id": trace_id}), 400

        _record_analyze_metrics(True, (time.time() - started) * 1000, selected_validation)
        scene_key = requirement.get("scene", "generic")
        scene_label = spec.get("workflow_name", "通用工作流")
        preview = build_preview_from_spec(spec)

        followup_text = (
            f"我已经完成模型主导规划，当前选择方案为 {planning['selected_candidate_id']}。\n"
            f"模式：{PLANNING_MODE}，候选数：{len(planning['candidates_brief'])}。"
        )

        return jsonify({
            "scene_key": scene_key,
            "scene_label": scene_label,
            "followup_text": followup_text,
            "preview": preview,
            "app_name_suggestion": spec.get("workflow_name", ""),
            "description_suggestion": spec.get("description", ""),
            "requirement": requirement,
            "workflow_spec": spec,
            "planning_mode": PLANNING_MODE,
            "candidates_brief": planning["candidates_brief"],
            "selected_candidate_id": planning["selected_candidate_id"],
            "validation_warnings": planning["validation_warnings"],
            "repair_rounds": planning["repair_rounds"],
            "artifact_id": planning["artifact_id"],
            "node_type_stats": selected_validation.get("stats", {}).get("type_counts", {}),
            "trace_id": trace_id,
        })

    except Exception as e:
        _record_analyze_metrics(False, (time.time() - started) * 1000, None)
        if "MODEL_UNAVAILABLE" in str(e):
            payload = _model_required_error_payload()
            payload["trace_id"] = trace_id
            log_event("analyze.blocked", trace_id, reason="model_unavailable_exception")
            return jsonify(payload), 503
        log_event("analyze.error", trace_id, error=str(e))
        return jsonify({"error": f"AI 需求分析失败: {str(e)}", "trace_id": trace_id}), 500


def load_dify_seed_template() -> dict:
    seed_path = os.path.join(YAML_TEMPLATE_DIR, "dify_seed_template.yml")
    if not os.path.exists(seed_path):
        raise FileNotFoundError("未找到 dify_seed_template.yml，请先从成功导入的 summary 模板复制一份")

    with open(seed_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_dify_named_seed(filename: str) -> dict:
    seed_path = os.path.join(YAML_TEMPLATE_DIR, filename)
    if not os.path.exists(seed_path):
        raise FileNotFoundError(f"未找到 {filename}")

    with open(seed_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _find_seed_node(seed_nodes: list, node_type: str) -> dict:
    for node in seed_nodes:
        data = node.get("data", {})
        if data.get("type") == node_type:
            return copy.deepcopy(node)
    raise ValueError(f"种子模板中未找到 type={node_type} 的节点")


def _find_seed_edge(seed_edges: list) -> dict:
    if not seed_edges:
        raise ValueError("种子模板中未找到 edges")
    return copy.deepcopy(seed_edges[0])


def _build_start_variables(inputs: list) -> list:
    variables = []
    for item in inputs:
        input_type = item.get("type", "text")
        dify_type = "paragraph" if input_type == "paragraph" else "text-input"

        variables.append({
            "default": "",
            "hint": "",
            "label": item.get("label", item.get("name", "input")),
            "options": [],
            "placeholder": "",
            "required": item.get("required", True),
            "type": dify_type,
            "variable": item.get("name", "input")
        })
    return variables


def _find_latest_text_source(edges: list, step_type_map: dict, current_step_id: str) -> str | None:
    """
    从当前节点往前找，找到最近一个真正能稳定输出文本的节点。
    跳过 ifelse 这种不产出 text 的路由节点。
    """
    visited = set()
    node_id = current_step_id

    while node_id and node_id not in visited:
        visited.add(node_id)

        previous_step_id = _find_previous_step_id(edges, node_id)
        if not previous_step_id:
            return None

        previous_type = step_type_map.get(previous_step_id)

        if previous_type in ("llm", "template", "knowledge_retrieval", "code", "tool", "parameter_extract", "variable_aggregator", "iteration", "loop"):
            return previous_step_id

        if previous_type == "ifelse":
            node_id = previous_step_id
            continue

        return None

    return None

def _find_latest_text_sources(edges: list, step_type_map: dict, current_step_id: str) -> list[str]:
    previous_ids = _find_previous_step_ids(edges, current_step_id)
    valid_sources = []

    for previous_step_id in previous_ids:
        previous_type = step_type_map.get(previous_step_id)
        if previous_type in ("llm", "template", "knowledge_retrieval", "code", "tool", "parameter_extract", "variable_aggregator", "iteration", "loop"):
            valid_sources.append(previous_step_id)

    return valid_sources

NODE_OUTPUT_FIELD_MAP = {
    "llm": "text",
    "template": "output",
    "ifelse": "result",
    "knowledge_retrieval": "result",
    "code": "result",
    "tool": "body",
    "parameter_extract": "text",
    "variable_aggregator": "output",
    "iteration": "text",
    "loop": "text",
}

_SPEC_INPUT_REF_RE = re.compile(r"\{\{\s*inputs\.([a-zA-Z0-9_]+)\s*\}\}")
_SPEC_STEP_REF_RE = re.compile(r"\{\{\s*steps\.([a-zA-Z0-9_]+)\.output(?:\.[a-zA-Z0-9_]+)?\s*\}\}")

def _spec_ref_to_value_selector(ref: str, inputs: list, step_type_map: dict) -> list[str] | None:
    if not isinstance(ref, str):
        return None
    text = ref.strip()
    m = _SPEC_INPUT_REF_RE.fullmatch(text)
    if m:
        name = m.group(1)
        return ["start", name]
    m = _SPEC_STEP_REF_RE.fullmatch(text)
    if m:
        step_id = m.group(1)
        stype = step_type_map.get(step_id, "llm")
        if step_id == "start":
            first_input_name = inputs[0]["name"] if inputs else "user_request"
            return ["start", first_input_name]
        field = NODE_OUTPUT_FIELD_MAP.get(stype, "text")
        return [step_id, field]
    return None

def _convert_spec_placeholders_to_dify(text: str, inputs: list, step_type_map: dict) -> str:
    if not isinstance(text, str) or not text:
        return ""
    converted = _SPEC_INPUT_REF_RE.sub(lambda m: f"{{{{#start.{m.group(1)}#}}}}", text)
    def _step_repl(m):
        step_id = m.group(1)
        stype = step_type_map.get(step_id, "llm")
        if step_id == "start":
            first_input_name = inputs[0]["name"] if inputs else "user_request"
            return f"{{{{#start.{first_input_name}#}}}}"
        field = NODE_OUTPUT_FIELD_MAP.get(stype, "text")
        return f"{{{{#{step_id}.{field}#}}}}"
    converted = _SPEC_STEP_REF_RE.sub(_step_repl, converted)
    return converted

def _resolve_prompt_input_var(step_type: str, step_id: str) -> str:
    if step_type == "ifelse":
        return ""
    field = NODE_OUTPUT_FIELD_MAP.get(step_type, "text")
    return f"{{{{#{step_id}.{field}#}}}}"


def _build_llm_prompt(
    step: dict,
    inputs: list,
    edges: list,
    step_type_map: dict,
    current_step_id: str
) -> str:
    cfg = step.get("config", {}) if isinstance(step.get("config"), dict) else {}
    prompt = (step.get("prompt") or cfg.get("prompt") or "").strip()
    prompt = _convert_spec_placeholders_to_dify(prompt, inputs, step_type_map).strip()

    if not prompt:
        prompt = "请根据用户输入完成任务。"

    input_block = []
    if inputs:
        input_block.append("用户输入：")
        for item in inputs:
            var_name = item.get("name", "input")
            input_block.append(f"- {var_name}: {{{{#start.{var_name}#}}}}")

    prev_block = []
    previous_source_ids = _find_latest_text_sources(edges, step_type_map, current_step_id)

    if previous_source_ids:
        for previous_source_id in previous_source_ids:
            previous_type = step_type_map.get(previous_source_id, "llm")
            previous_var = _resolve_prompt_input_var(previous_type, previous_source_id)
            if previous_var:
                if previous_type == "knowledge_retrieval":
                    prev_block.append(f"【背景知识（来自知识库）】:\n- {previous_source_id}: {previous_var}")
                elif previous_type == "tool":
                    prev_block.append(f"【工具调用结果】:\n- {previous_source_id}: {previous_var}")
                elif previous_type == "code":
                    prev_block.append(f"【代码计算/处理结果】:\n- {previous_source_id}: {previous_var}")
                else:
                    prev_block.append(f"【上游节点输出结果】:\n- {previous_source_id}: {previous_var}")

    final_prompt = prompt
    if input_block:
        final_prompt += "\n\n" + "\n".join(input_block)
    if prev_block:
        final_prompt += "\n\n" + "\n".join(prev_block)

    guard = []
    if ("只输出" not in final_prompt) and ("不要输出" not in final_prompt):
        guard.append("输出要求：")
        guard.append("- 只输出最终结果，不要输出推理过程或解释")
        guard.append("- 不要输出 markdown 代码块围栏（```）")
    if guard:
        final_prompt += "\n\n" + "\n".join(guard)

    return final_prompt.strip()


def _find_previous_step_id(edges: list, current_step_id: str) -> str | None:
    for edge in edges:
        if edge.get("target") == current_step_id:
            source = edge.get("source")
            if source != "start":
                return source
    return None

def _find_previous_step_ids(edges: list, current_step_id: str) -> list[str]:
    result = []
    for edge in edges:
        if edge.get("target") == current_step_id:
            source = edge.get("source")
            if source and source != "start":
                result.append(source)
    return result

def _find_answer_source_id(edges: list, answer_step_id: str) -> str | None:
    for edge in edges:
        if edge.get("target") == answer_step_id:
            return edge.get("source")
    return None

def _resolve_output_var(step_type: str, step_id: str) -> str:
    field = NODE_OUTPUT_FIELD_MAP.get(step_type, "text")
    return f"{{{{#{step_id}.{field}#}}}}"


def _headers_to_dify_string(headers: Any) -> str:
    if isinstance(headers, str):
        return headers.strip()
    if isinstance(headers, dict):
        lines = []
        for k, v in headers.items():
            if k and v is not None:
                lines.append(f"{k}: {v}")
        return "\n".join(lines)
    return ""


def _resolve_tool_config(step: dict, inputs: list, step_type_map: dict) -> dict:
    config = step.get("config", {}) if isinstance(step, dict) else {}
    if not isinstance(config, dict):
        config = {}
    method = str(config.get("method", "get")).lower().strip()
    if method not in {"get", "post", "put", "delete", "patch"}:
        method = "get"

    url = str(config.get("url", "https://httpbin.org/get")).strip()
    if not _tool_url_is_safe(url):
        url = "https://httpbin.org/get"

    headers = _headers_to_dify_string(config.get("headers"))
    params = config.get("params", "")
    if isinstance(params, dict):
        params = "&".join([f"{k}={v}" for k, v in params.items()])
    elif not isinstance(params, str):
        params = ""

    body_template = config.get("body", "")
    body = {"type": "none", "data": []}
    if isinstance(body_template, str) and body_template.strip() and method in {"post", "put", "patch"}:
        body = {"type": "raw-text", "data": body_template}

    raw_variables = config.get("variables", [])
    variables = []
    if isinstance(raw_variables, list):
        variables = raw_variables
    elif isinstance(raw_variables, dict):
        for k, v in raw_variables.items():
            if not k:
                continue
            selector = _spec_ref_to_value_selector(str(v), inputs, step_type_map)
            if selector:
                variables.append({"variable": str(k), "value_selector": selector})

    return {
        "method": method,
        "url": url,
        "headers": headers,
        "params": params,
        "body": body,
        "variables": variables,
    }


def _resolve_code_config(step: dict, inputs: list, step_type_map: dict) -> dict:
    config = step.get("config", {}) if isinstance(step, dict) else {}
    if not isinstance(config, dict):
        config = {}

    first_input_name = inputs[0]["name"] if inputs else "user_request"
    example_key = config.get("example_key", "")
    user_script = config.get("script", "")
    code_language = str(config.get("language", "python3")).strip().lower() or "python3"
    if code_language in {"python", "py"}:
        code_language = "python3"
    elif code_language in {"javascript", "js"}:
        code_language = "javascript"
    elif code_language not in {"python3", "javascript"}:
        code_language = "python3"

    code = ""
    if isinstance(user_script, str) and user_script.strip():
        code = user_script.strip() + "\n"
    elif isinstance(example_key, str) and example_key in CODE_TEMPLATE_LIBRARY:
        code = CODE_TEMPLATE_LIBRARY[example_key]
    else:
        code = CODE_TEMPLATE_LIBRARY["clean_text"]

    raw_variables = config.get("variables", [])
    variables = []
    if isinstance(raw_variables, list):
        variables = raw_variables
    elif isinstance(raw_variables, dict):
        for k, v in raw_variables.items():
            if not k:
                continue
            selector = _spec_ref_to_value_selector(str(v), inputs, step_type_map)
            if selector:
                variables.append({"variable": str(k), "value_selector": selector})
    if not variables:
        variables = [{"variable": "input_text", "value_selector": ["start", first_input_name]}]

    outputs = config.get("outputs", {})
    if not isinstance(outputs, dict) or not outputs:
        outputs = {"result": {"type": "string", "children": None}}

    return {
        "code_language": code_language,
        "code": code,
        "variables": variables,
        "outputs": outputs,
    }


def _build_step_branch_map(edges: list) -> dict:
    step_branch_map = {}

    for e in edges:
        if e.get("source") == "ifelse_route" and e.get("branch"):
            step_branch_map[e["target"]] = e["branch"]

    changed = True
    while changed:
        changed = False
        for e in edges:
            source = e.get("source")
            target = e.get("target")
            if source in step_branch_map and target not in step_branch_map:
                step_branch_map[target] = step_branch_map[source]
                changed = True

    return step_branch_map


def _normalize_branch_y_map(y_base: int) -> dict:
    return {
        "option_a": y_base - 120,
        "option_b": y_base + 120,
        "marketing": y_base - 120,
        "general": y_base + 120,
        "literal": y_base - 120,
        "free": y_base + 120,
        "brief": y_base - 120,
        "detailed": y_base + 120,
        "direct": y_base - 180,
        "knowledge": y_base - 60,
        "compute": y_base + 60,
        "tool": y_base + 180,
        "retrieval": y_base + 120,
    }


def compile_workflow_spec_to_dify_yaml(spec: dict) -> str:
    """
    把通用 spec 编译成 Dify DSL
    当前支持 start / llm / ifelse / template / answer / knowledge_retrieval / code / tool 及若干扩展节点的编译映射
    """
    seed = load_dify_seed_template()

    app_name = spec.get("workflow_name", "通用工作流")
    description = spec.get("description", "由 AI 自动生成的工作流")
    inputs = spec.get("inputs", [])
    steps = spec.get("steps", [])
    edges = spec.get("edges", [])

    # 顶层 app 信息
    if "app" in seed:
        seed["app"]["name"] = app_name
        seed["app"]["description"] = description

    graph = seed.get("workflow", {}).get("graph", {})
    seed_nodes = graph.get("nodes", [])
    seed_edges = graph.get("edges", [])

    knowledge_seed = load_dify_named_seed("dify_seed_knowledge.yml")
    code_seed_file = load_dify_named_seed("dify_seed_code.yml")
    tool_seed_file = load_dify_named_seed("dify_seed_tool.yml")

    knowledge_seed_nodes = knowledge_seed.get("workflow", {}).get("graph", {}).get("nodes", [])
    code_seed_nodes = code_seed_file.get("workflow", {}).get("graph", {}).get("nodes", [])
    tool_seed_nodes = tool_seed_file.get("workflow", {}).get("graph", {}).get("nodes", [])

    start_seed = _find_seed_node(seed_nodes, "start")
    llm_seed = _find_seed_node(seed_nodes, "llm")
    ifelse_seed = _find_seed_node(seed_nodes, "if-else")
    template_seed = _find_seed_node(seed_nodes, "template-transform")
    answer_seed = _find_seed_node(seed_nodes, "answer")

    knowledge_node_seed = _find_seed_node(knowledge_seed_nodes, "knowledge-retrieval")
    code_node_seed = _find_seed_node(code_seed_nodes, "code")
    tool_node_seed = _find_seed_node(tool_seed_nodes, "http-request")

    edge_seed = _find_seed_edge(seed_edges)

    compiled_nodes = []
    compiled_edges = []
    step_id_map = {}
    step_type_map = _get_step_type_map(steps)

    def _calculate_node_positions(steps: list, edges: list) -> dict:
        node_ids = [s.get("id") for s in steps if isinstance(s, dict) and s.get("id")]
        adj = {sid: [] for sid in node_ids}
        in_degree = {sid: 0 for sid in node_ids}
        for edge in edges:
            source = edge.get("source")
            target = edge.get("target")
            if source in adj and target in in_degree:
                adj[source].append(target)
                in_degree[target] += 1
                
        queue = [sid for sid in node_ids if in_degree.get(sid, 0) == 0]
        levels = {sid: 0 for sid in node_ids}
        
        while queue:
            curr = queue.pop(0)
            for neighbor in adj.get(curr, []):
                levels[neighbor] = max(levels[neighbor], levels[curr] + 1)
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
                    
        positions = {}
        x_base = 80
        x_gap = 300
        y_base = 280
        y_gap = 150
        
        level_counts = {}
        for node_id, level in levels.items():
            count = level_counts.get(level, 0)
            positions[node_id] = {
                "x": x_base + level * x_gap,
                "y": y_base + count * y_gap
            }
            level_counts[level] = count + 1
            
        return positions

    node_positions = _calculate_node_positions(steps, edges)
    scene = spec.get("scene", "generic")
    output_contract = spec.get("output_contract", {}) or {}
    answer_step_id = next((s.get("id") for s in steps if isinstance(s, dict) and s.get("type") == "answer" and s.get("id")), None)
    answer_source_id = _find_answer_source_id(edges, answer_step_id) if answer_step_id else None
    formatting_prompt = build_formatting_prompt(scene, output_contract) if output_contract else ""
    formatting_target_llm_id = answer_source_id if answer_source_id and step_type_map.get(answer_source_id) == "llm" else None

    # 先编译节点
    for idx, step in enumerate(steps):
        step_type = step.get("type")
        step_id = step.get("id", _new_id(step_type or "node"))
        step_title = step.get("title", step_id)

        pos = node_positions.get(step_id, {"x": 80, "y": 280})
        node_x = pos["x"]
        node_y = pos["y"]

        if step_type == "start":
            node = copy.deepcopy(start_seed)
            node["id"] = step_id
            node["position"] = {"x": node_x, "y": node_y}
            node["positionAbsolute"] = {"x": node_x, "y": node_y}

            node["data"]["title"] = step_title
            node["data"]["variables"] = _build_start_variables(inputs)

        elif step_type == "llm":
            node = copy.deepcopy(llm_seed)
            node["id"] = step_id
            node["position"] = {"x": node_x, "y": node_y}
            node["positionAbsolute"] = {"x": node_x, "y": node_y}

            node["data"]["title"] = step_title

            prompt_text = _build_llm_prompt(
                step=step,
                inputs=inputs,
                edges=edges,
                step_type_map=step_type_map,
                current_step_id=step_id
            )

            if formatting_prompt and (step_id in {"llm_generate", formatting_target_llm_id}):
                prompt_text = prompt_text + "\n\n" + formatting_prompt

            # 兼容 prompt_template 结构
            if "prompt_template" in node["data"] and node["data"]["prompt_template"]:
                node["data"]["prompt_template"][0]["text"] = prompt_text
            else:
                node["data"]["prompt_template"] = [
                    {
                        "id": _new_id("prompt"),
                        "role": "system",
                        "text": prompt_text
                    }
                ]


        elif step_type == "ifelse":
            node = copy.deepcopy(ifelse_seed)
            node["id"] = step_id
            node["position"] = {"x": node_x, "y": node_y}
            node["positionAbsolute"] = {"x": node_x, "y": node_y}

            node["data"]["title"] = step_title

            previous_step_id = _find_previous_step_id(edges, step_id)
            if not previous_step_id:
                previous_step_id = "llm_intent"

            config = step.get("config", {}) or {}
            raw_cases = config.get("cases", [])

            node["data"]["cases"] = []

            for case in raw_cases:
                case_id = case.get("id") or case.get("case_id")
                if not case_id:
                    continue

                node["data"]["cases"].append({
                    "case_id": case_id,
                    "id": case_id,
                    "logical_operator": "or",
                    "conditions": [
                        {
                            "id": _new_id("cond"),
                            "varType": "string",
                            "comparison_operator": "contains",
                            "value": f"ROUTE={case_id}",
                            "variable_selector": [previous_step_id, "text"]
                        }
                    ]
                })

            existing_case_ids = {str(c.get("case_id") or c.get("id")) for c in node["data"]["cases"] if isinstance(c, dict)}
            outgoing_edges = [e for e in edges if isinstance(e, dict) and e.get("source") == step_id]
            for oe in outgoing_edges:
                branch = oe.get("branch") or oe.get("source_handle")
                if not branch:
                    continue
                branch = str(branch)
                if branch in existing_case_ids:
                    continue
                node["data"]["cases"].append({
                    "case_id": branch,
                    "id": branch,
                    "logical_operator": "or",
                    "conditions": [
                        {
                            "id": _new_id("cond"),
                            "varType": "string",
                            "comparison_operator": "contains",
                            "value": f"ROUTE={branch}",
                            "variable_selector": [previous_step_id, "text"]
                        }
                    ]
                })

           


        elif step_type == "template":
            node = copy.deepcopy(template_seed)
            node["id"] = step_id
            node["position"] = {"x": node_x, "y": node_y}
            node["positionAbsolute"] = {"x": node_x, "y": node_y}

            node["data"]["title"] = step_title

            previous_step_id = _find_previous_step_id(edges, step_id)
            if not previous_step_id:
                previous_step_id = _pick_default_target_id(spec) or "llm_generate"
            previous_step_type = step_type_map.get(previous_step_id, "llm")
            previous_field = NODE_OUTPUT_FIELD_MAP.get(previous_step_type, "text")

            scene = spec.get("scene", "generic")
            output_contract = spec.get("output_contract", {}) or {}
            template_text = build_output_template(scene, output_contract)
            node["data"]["template"] = template_text
            node["data"]["variables"] = [
                {
                    "variable": "arg1",
                    "value_selector": [previous_step_id, previous_field]
                }
            ]

           

        elif step_type == "answer":
            node = copy.deepcopy(answer_seed)
            node["id"] = step_id
            node["position"] = {"x": node_x, "y": node_y}
            node["positionAbsolute"] = {"x": node_x, "y": node_y}

            node["data"]["title"] = step_title

            answer_source = _find_answer_source_id(edges, step_id)
            if not answer_source:
                preferred_ids = ["template_output", "llm_review", "llm_generate"]
                existing_step_ids = {s.get("id") for s in steps}
                for pid in preferred_ids:
                    if pid in existing_step_ids:
                        answer_source = pid
                        break

            if not answer_source:
                candidate_steps = [s for s in steps if s.get("type") in ("template", "llm")]
                answer_source = candidate_steps[-1]["id"] if candidate_steps else "llm_generate"

            source_type = step_type_map.get(answer_source, "llm")
            node["data"]["answer"] = _resolve_output_var(source_type, answer_source)

        elif step_type == "knowledge_retrieval":
            node = copy.deepcopy(knowledge_node_seed)
            node["id"] = step_id
            node["position"] = {"x": node_x, "y": node_y}
            node["positionAbsolute"] = {"x": node_x, "y": node_y}

            node["data"]["title"] = step_title

            # 查询变量指向 start 的 sys.query
            first_input_name = inputs[0]["name"] if inputs else "user_query"
            node["data"]["query_variable_selector"] = ["start", first_input_name]

        elif step_type == "code":
            node = copy.deepcopy(code_node_seed)
            node["id"] = step_id
            node["position"] = {"x": node_x, "y": node_y}
            node["positionAbsolute"] = {"x": node_x, "y": node_y}

            node["data"]["title"] = step_title
            code_cfg = _resolve_code_config(step, inputs, step_type_map)
            node["data"]["code_language"] = code_cfg["code_language"]
            node["data"]["code"] = code_cfg["code"]
            node["data"]["variables"] = code_cfg["variables"]
            node["data"]["outputs"] = code_cfg["outputs"]
            if isinstance(step.get("config"), dict) and step["config"].get("error_strategy"):
                node["data"]["error_strategy"] = step["config"]["error_strategy"]
            else:
                node["data"].pop("error_strategy", None)

        elif step_type == "tool":
            node = copy.deepcopy(tool_node_seed)
            node["id"] = step_id
            node["position"] = {"x": node_x, "y": node_y}
            node["positionAbsolute"] = {"x": node_x, "y": node_y}

            node["data"]["title"] = step_title
            tool_cfg = _resolve_tool_config(step, inputs, step_type_map)
            node["data"]["method"] = tool_cfg["method"]
            node["data"]["url"] = tool_cfg["url"]
            node["data"]["params"] = tool_cfg["params"]
            node["data"]["headers"] = tool_cfg["headers"]
            node["data"]["body"] = tool_cfg["body"]
            node["data"]["variables"] = tool_cfg["variables"]
            if isinstance(step.get("config"), dict) and step["config"].get("error_strategy"):
                node["data"]["error_strategy"] = step["config"]["error_strategy"]
            else:
                node["data"].pop("error_strategy", None)

        elif step_type == "variable_aggregator":
            node = copy.deepcopy(code_node_seed)
            node["id"] = step_id
            node["position"] = {"x": node_x, "y": node_y}
            node["positionAbsolute"] = {"x": node_x, "y": node_y}

            node["data"]["title"] = step_title

            incoming_edges = [e for e in edges if isinstance(e, dict) and e.get("target") == step_id]
            variables = []
            arg_names = []
            for i, e in enumerate(incoming_edges):
                src = e.get("source")
                if not src:
                    continue
                src_type = step_type_map.get(src, "llm")
                src_field = NODE_OUTPUT_FIELD_MAP.get(src_type, "text")
                arg = f"arg{i + 1}"
                arg_names.append(arg)
                variables.append({"variable": arg, "value_selector": [src, src_field]})

            node["data"]["variables"] = variables
            node["data"]["outputs"] = {"output": {"type": "string", "children": None}}

            params = ", ".join([f"{name}: str = \"\"" for name in arg_names]) if arg_names else ""
            lines = []
            lines.append("import json")
            lines.append("")
            lines.append(f"def main({params}):")
            lines.append("    values = []")
            for name in arg_names:
                lines.append(f"    values.append({name})")
            lines.append("    for v in values:")
            lines.append("        if v is None:")
            lines.append("            continue")
            lines.append("        if isinstance(v, str) and v.strip():")
            lines.append("            return {\"output\": v}")
            lines.append("        if not isinstance(v, str):")
            lines.append("            try:")
            lines.append("                s = json.dumps(v, ensure_ascii=False)")
            lines.append("                if isinstance(s, str) and s.strip():")
            lines.append("                    return {\"output\": s}")
            lines.append("            except Exception:")
            lines.append("                pass")
            lines.append("    return {\"output\": \"\"}")

            node["data"]["code_language"] = "python3"
            node["data"]["code"] = "\n" + "\n".join(lines) + "\n"

        elif step_type in {"parameter_extract", "iteration", "loop"}:
            node = copy.deepcopy(llm_seed)
            node["id"] = step_id
            node["position"] = {"x": node_x, "y": node_y}
            node["positionAbsolute"] = {"x": node_x, "y": node_y}

            node["data"]["title"] = step_title
            prompt_text = _build_llm_prompt(
                step=step,
                inputs=inputs,
                edges=edges,
                step_type_map=step_type_map,
                current_step_id=step_id
            )
            if step_type == "parameter_extract":
                cfg = step.get("config", {}) if isinstance(step.get("config"), dict) else {}
                schema_text = json.dumps(cfg.get("schema", {}), ensure_ascii=False)
                prompt_text = prompt_text + "\n\n" + f"请把关键信息提取为严格 JSON（只输出 JSON）：\n{schema_text}"
            if step_type == "iteration":
                prompt_text = prompt_text + "\n\n" + "请对输入中的数组/列表逐项处理，输出 JSON 数组（只输出 JSON）。"
            if step_type == "loop":
                prompt_text = prompt_text + "\n\n" + "请进行最多 3 轮自我改进：每轮先指出缺陷再给出改进版本。最终只输出最终版本。"

            if "prompt_template" in node["data"] and node["data"]["prompt_template"]:
                node["data"]["prompt_template"][0]["text"] = prompt_text
            else:
                node["data"]["prompt_template"] = [{"id": _new_id("prompt"), "role": "system", "text": prompt_text}]

        else:
            continue

        step_id_map[step_id] = step_id
        compiled_nodes.append(node)

         # 再编译边
    for e in edges:
        source = e.get("source")
        target = e.get("target")

        if source not in step_id_map or target not in step_id_map:
            continue

        source_step_type = step_type_map.get(source, "llm")
        target_step_type = step_type_map.get(target, "llm")

        edge = copy.deepcopy(edge_seed)

        source_handle = _resolve_source_handle(source_step_type, e)
        target_handle = _resolve_target_handle(target_step_type)

        edge["id"] = f"{source}-{source_handle}-{target}-{target_handle}"
        edge["source"] = source
        edge["target"] = target
        edge["sourceHandle"] = source_handle
        edge["targetHandle"] = target_handle
        edge["type"] = "custom"

        if "data" not in edge or not isinstance(edge["data"], dict):
            edge["data"] = {}

        edge["data"]["sourceType"] = _to_dify_node_type(source_step_type)
        edge["data"]["targetType"] = _to_dify_node_type(target_step_type)
        edge["data"]["isInIteration"] = False
        edge["data"]["isInLoop"] = False

        compiled_edges.append(edge)

    # 写回 graph
    nodes_by_id = {n.get("id"): n for n in compiled_nodes if isinstance(n, dict) and n.get("id")}
    ifelse_case_ids: dict[str, set[str]] = {}
    for nid, node in nodes_by_id.items():
        data = node.get("data", {}) if isinstance(node.get("data"), dict) else {}
        if data.get("type") != "if-else":
            continue
        case_ids = {
            str(c.get("case_id") or c.get("id"))
            for c in (data.get("cases") or [])
            if isinstance(c, dict) and (c.get("case_id") or c.get("id"))
        }
        ifelse_case_ids[str(nid)] = case_ids

    if ifelse_case_ids:
        compiled_edges = [
            e for e in compiled_edges
            if not (
                isinstance(e, dict)
                and str(e.get("source") or "") in ifelse_case_ids
                and str(e.get("sourceHandle") or "") not in ifelse_case_ids[str(e.get("source"))]
            )
        ]

    seed["workflow"]["graph"]["nodes"] = compiled_nodes
    seed["workflow"]["graph"]["edges"] = compiled_edges

    return yaml.safe_dump(
        seed,
        allow_unicode=True,
        sort_keys=False
    )


def validate_compiled_dify_yaml(yaml_content: str) -> tuple[bool, str]:
    try:
        parsed = yaml.safe_load(yaml_content)
    except Exception as e:
        return False, f"YAML 解析失败: {str(e)}"

    if not isinstance(parsed, dict):
        return False, "YAML 顶层结构非法"

    workflow = parsed.get("workflow", {})
    graph = workflow.get("graph", {}) if isinstance(workflow, dict) else {}
    nodes = graph.get("nodes", []) if isinstance(graph, dict) else []
    edges = graph.get("edges", []) if isinstance(graph, dict) else []
    if not isinstance(nodes, list) or not nodes:
        return False, "编译结果缺少 graph.nodes"
    if not isinstance(edges, list):
        return False, "编译结果 graph.edges 非数组"

    ids = set()
    nodes_by_id: dict[str, dict] = {}
    for idx, node in enumerate(nodes):
        if not isinstance(node, dict):
            return False, f"graph.nodes[{idx}] 非对象"
        node_id = node.get("id")
        if not node_id:
            return False, f"graph.nodes[{idx}] 缺少 id"
        ids.add(node_id)
        if isinstance(node_id, str):
            nodes_by_id[node_id] = node

    for idx, edge in enumerate(edges):
        if not isinstance(edge, dict):
            return False, f"graph.edges[{idx}] 非对象"
        if edge.get("source") not in ids or edge.get("target") not in ids:
            return False, f"graph.edges[{idx}] 引用了不存在节点"

    outgoing: dict[str, list[dict]] = {}
    for edge in edges:
        if isinstance(edge, dict) and edge.get("source"):
            outgoing.setdefault(edge["source"], []).append(edge)

    for node_id, node in nodes_by_id.items():
        data = node.get("data", {}) if isinstance(node, dict) else {}
        if not isinstance(data, dict):
            continue
        if data.get("error_strategy") == "fail-branch":
            outs = outgoing.get(node_id, [])
            handles = {str(e.get("sourceHandle") or "source") for e in outs if isinstance(e, dict)}
            if "success-branch" not in handles or "fail-branch" not in handles:
                return False, f"节点 {node_id} error_strategy=fail-branch 但缺少 success/fail 分支连边"
        if data.get("type") == "if-else":
            outs = outgoing.get(node_id, [])
            raw_cases = data.get("cases", [])
            case_ids = {str(c.get("case_id") or c.get("id")) for c in raw_cases if isinstance(c, dict) and (c.get("case_id") or c.get("id"))}
            for edge in outs:
                if not isinstance(edge, dict):
                    continue
                handle = str(edge.get("sourceHandle") or "")
                if handle and handle not in case_ids:
                    return False, f"ifelse 节点 {node_id} 存在无效分支连边 sourceHandle={handle}"

    return True, ""


def _resolve_source_handle(source_step_type: str, edge_info: dict | None = None) -> str:
    if source_step_type == "ifelse":
        info = edge_info or {}
        branch = info.get("branch") or info.get("source_handle")
        return str(branch) if branch else "false"
    handle = (edge_info or {}).get("source_handle")
    if handle:
        return str(handle)
    branch = (edge_info or {}).get("branch")
    if branch:
        return str(branch)
    return "source"

def _resolve_target_handle(target_step_type: str) -> str:
    return "target"


def _to_dify_node_type(step_type: str) -> str:
    mapping = {
        "start": "start",
        "llm": "llm",
        "ifelse": "if-else",
        "template": "template-transform",
        "answer": "answer",
        "knowledge_retrieval": "knowledge-retrieval",
        "code": "code",
        "tool": "http-request",
        "parameter_extract": "llm",
        "variable_aggregator": "code",
        "iteration": "llm",
        "loop": "llm",
    }
    return mapping.get(step_type, "llm")


def _import_yaml_to_dify(yaml_content: str) -> tuple[bool, dict]:
    if not (DIFY_API_URL and DIFY_API_KEY):
        return False, {"error": "DIFY_API_URL 或 DIFY_API_KEY 未配置"}
    endpoints = [
        "/console/api/apps/imports",
        "/console/api/apps/uploads/imports",
    ]
    headers = {"Authorization": f"Bearer {DIFY_API_KEY}"}
    last_error = None

    for path in endpoints:
        url = f"{DIFY_API_URL}{path}"
        try:
            response = requests.post(
                url,
                headers={**headers, "Content-Type": "application/x-yaml"},
                data=yaml_content.encode("utf-8"),
                timeout=20,
            )
            if response.status_code >= 400:
                last_error = {
                    "endpoint": path,
                    "status_code": response.status_code,
                    "body": response.text,
                }
                continue
            try:
                payload = response.json()
            except Exception:
                payload = {"raw": response.text}

            job_id = (
                payload.get("jobId")
                or payload.get("job_id")
                or payload.get("id")
                or payload.get("data", {}).get("jobId")
                if isinstance(payload, dict)
                else None
            )
            return True, {
                "endpoint": path,
                "status_code": response.status_code,
                "job_id": job_id,
                "payload": payload,
            }
        except Exception as e:
            last_error = {"endpoint": path, "error": str(e)}

    return False, {"error": "Dify import failed", "detail": last_error}


@app.route("/generate", methods=["POST"])
def generate():
    started = time.time()
    trace_id = request.headers.get("X-Trace-Id") or f"trace_{uuid.uuid4().hex[:10]}"
    RUNTIME_METRICS["generate_total"] += 1
    data = request.get_json() or {}
    scene_key = data.get("scene_key", "unknown")
    app_name = data.get("app_name", "").strip()
    description = data.get("description", "").strip()
    workflow_spec = data.get("workflow_spec")
    requirement = data.get("requirement")
    strict_validation = bool(data.get("strict_validation", True))
    import_mode = str(data.get("import_mode", "download_only")).strip().lower()
    auto_import_to_dify = bool(data.get("auto_import_to_dify", False) or import_mode == "download_and_import")

    if not model_ready():
        RUNTIME_METRICS["generate_fail"] += 1
        RUNTIME_METRICS["generate_latency_ms"].append((time.time() - started) * 1000)
        payload = _model_required_error_payload()
        payload["trace_id"] = trace_id
        log_event("generate.blocked", trace_id, reason="model_unavailable")
        return jsonify(payload), 503

    if not workflow_spec or not isinstance(workflow_spec, dict):
        RUNTIME_METRICS["generate_fail"] += 1
        RUNTIME_METRICS["generate_latency_ms"].append((time.time() - started) * 1000)
        return jsonify({"error": "当前没有可生成的工作流 spec，请先点击分析需求。", "trace_id": trace_id}), 400

    base_spec = copy.deepcopy(workflow_spec)

    if requirement and isinstance(requirement, dict):
        base_spec["requirement_meta"] = requirement

    spec = apply_user_config_to_spec(base_spec, data)

    if app_name:
        spec["workflow_name"] = app_name
    if description:
        spec["description"] = description

    effective_requirement = None
    if isinstance(requirement, dict) and requirement:
        effective_requirement = requirement
    else:
        effective_requirement = spec.get("requirement_meta") if isinstance(spec.get("requirement_meta"), dict) else {}
    spec, normalize_warnings = normalize_workflow_spec_v2(spec, effective_requirement)

    validation = validate_workflow_spec_v2(spec, MAX_NODE_LIMIT)
    ok, err = validate_workflow_spec(spec)
    if strict_validation and (not ok):
        RUNTIME_METRICS["generate_fail"] += 1
        RUNTIME_METRICS["generate_latency_ms"].append((time.time() - started) * 1000)
        return jsonify({"error": f"生成前工作流结构无效：{err}", "trace_id": trace_id}), 400

    try:
        log_event("generate.start", trace_id, node_count=len(spec.get("steps", [])), edge_count=len(spec.get("edges", [])))
        compile_started = time.time()
        yaml_content = compile_workflow_spec_to_dify_yaml(spec)
        RUNTIME_METRICS["compile_latency_ms"].append((time.time() - compile_started) * 1000)
        yaml_ok, yaml_err = validate_compiled_dify_yaml(yaml_content)
        if not yaml_ok:
            raise ValueError(f"编译结果 YAML 校验失败：{yaml_err}")
        RUNTIME_METRICS["compile_success"] += 1
    except Exception as e:
        RUNTIME_METRICS["compile_fail"] += 1
        RUNTIME_METRICS["generate_fail"] += 1
        RUNTIME_METRICS["generate_latency_ms"].append((time.time() - started) * 1000)
        log_event("generate.compile_error", trace_id, error=str(e))
        return jsonify({"error": f"编译失败：{str(e)}", "trace_id": trace_id}), 500

    filename = f"{scene_key}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yml"
    filepath = os.path.join(GENERATED_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    dify_import = None
    dify_import_status = "not_requested"
    if auto_import_to_dify:
        import_started = time.time()
        imported, payload = _import_yaml_to_dify(yaml_content)
        RUNTIME_METRICS["import_latency_ms"].append((time.time() - import_started) * 1000)
        dify_import = payload
        if imported:
            RUNTIME_METRICS["dify_import_success"] += 1
            dify_import_status = "success"
        else:
            RUNTIME_METRICS["dify_import_fail"] += 1
            dify_import_status = "failed"
        log_event("generate.import_done", trace_id, import_status=dify_import_status)

    RUNTIME_METRICS["generate_success"] += 1
    RUNTIME_METRICS["generate_latency_ms"].append((time.time() - started) * 1000)

    response = {
        "message": "YAML 生成成功",
        "filename": filename,
        "download_url": f"/download/{filename}",
        "yaml_content": yaml_content,
        "workflow_spec": spec,
        "requirement": spec.get("requirement_meta", {}),
        "planning_mode": spec.get("meta", {}).get("planning_mode", PLANNING_MODE),
        "validation_warnings": validation.get("warnings", []),
        "normalize_warnings": normalize_warnings,
        "dify_import": dify_import,
        "dify_import_status": dify_import_status,
        "dify_console_url": DIFY_CONSOLE_URL or DIFY_API_URL,
        "import_mode": "download_and_import" if auto_import_to_dify else "download_only",
        "trace_id": trace_id,
    }

    return jsonify(response)

@app.route("/download/<path:filename>")
def download_file(filename):
    return send_from_directory(GENERATED_DIR, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)

