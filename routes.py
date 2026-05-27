"""Flask route handlers."""
import os
import copy
import json
import time
import uuid
import yaml
import statistics
from flask import render_template, request, jsonify, send_from_directory, Response
from datetime import datetime

from llm_client import (
    MODEL_RUNTIME, _refresh_model_runtime, model_ready,
    _model_required_error_payload, test_deepseek_connection,
    get_proxy_env_snapshot, _has_broken_local_proxy, get_asset_version,
    DIFY_API_URL, DIFY_API_KEY, DIFY_CONSOLE_URL,
    DEEPSEEK_API_KEY, FALLBACK_API_KEY,
)
from utils import (
    MAX_NODE_LIMIT, PLANNING_MODE, PROMPT_VERSION, SCHEMA_VERSION,
    RUNTIME_METRICS, CODE_TEMPLATE_LIBRARY, ARTIFACT_DIR, SUPPORTED_STEP_TYPES,
    _record_analyze_metrics, _p95, log_event,
)
from spec_analysis import analyze_with_llm_v2, llm_repair_workflow_spec_v2
from spec_validation import validate_workflow_spec_v2
from spec_normalization import (
    deterministic_fix_workflow_spec_v2,
    normalize_workflow_spec_v2,
)
from legacy import (
    apply_user_config_to_spec, validate_workflow_spec,
    build_preview_from_spec, schema_self_check,
)
from yaml_compiler import (
    compile_workflow_spec_to_dify_yaml,
    validate_compiled_dify_yaml,
    _import_yaml_to_dify,
)
import yaml_compiler as yc

# Set by app.py
GENERATED_DIR = ""
YAML_TEMPLATE_DIR = ""


def register_routes(app):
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

    @app.route("/artifact-list", methods=["GET"])
    def list_artifacts():
        artifacts = []
        if os.path.isdir(ARTIFACT_DIR):
            for fname in sorted(os.listdir(ARTIFACT_DIR), reverse=True):
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(ARTIFACT_DIR, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        payload = json.load(f)
                    artifact_id = fname.replace(".json", "")
                    artifacts.append({
                        "id": artifact_id,
                        "label": payload.get("requirement", {}).get("app_name", "") or payload.get("workflow_spec", {}).get("workflow_name", ""),
                        "date": payload.get("created_at", ""),
                        "node_count": len(payload.get("workflow_spec", {}).get("steps", [])),
                    })
                except Exception:
                    artifacts.append({"id": fname.replace(".json", ""), "label": "", "date": "", "node_count": 0})
        return jsonify({"artifacts": artifacts[:50]})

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
