"""Requirement analysis and candidate planning pipeline (v2)."""
import copy
import time
import json
from datetime import datetime
from utils import (
    PLANNING_MODE, PROMPT_VERSION, SCHEMA_VERSION, SUPPORTED_STEP_TYPES,
    MAX_NODE_LIMIT,
    _safe_json_load_dict, _save_artifact,
    DEFAULT_ALLOW_AUTOFIX_IFELSE, DEFAULT_ALLOW_AUTOWRAP_FAIL_BRANCH,
    DEFAULT_MAX_FAIL_BRANCH_NODES, SAFE_TOOL_HOSTS, CODE_TEMPLATE_LIBRARY,
)
from llm_client import MODEL_RUNTIME, _refresh_model_runtime, call_llm_chat, model_ready, DEEPSEEK_MODEL
from spec_validation import validate_workflow_spec_v2
from spec_normalization import (
    deterministic_fix_workflow_spec_v2,
    normalize_workflow_spec_v2,
)


def _coerce_scene(scene: str) -> str:
    allowed = {"summary", "translation", "qa", "web_summary", "generic"}
    if scene == "xiaohongshu":
        return "generic"
    if scene not in allowed:
        return "generic"
    return scene


def _normalize_requirement_v2(requirement: dict, user_input: str) -> dict:
    if not isinstance(requirement, dict):
        requirement = {}

    result = copy.deepcopy(requirement)
    result.setdefault("app_name", "通用工作流")
    result.setdefault("description", "由模型结构化解析的工作流需求")
    result["scene"] = _coerce_scene(result.get("scene", "generic"))
    result.setdefault("user_goal", user_input)
    result.setdefault("inputs", [])
    result.setdefault("output_contract", {})
    result.setdefault("capabilities", [])
    result.setdefault("node_preferences", {})
    result.setdefault("runtime_config", {})
    result.setdefault("constraints", [])

    if not isinstance(result["inputs"], list):
        result["inputs"] = []
    if not result["inputs"]:
        result["inputs"] = [
            {"name": "user_request", "label": "用户输入", "type": "paragraph", "required": True}
        ]

    if not isinstance(result["capabilities"], list):
        result["capabilities"] = []

    node_preferences = result["node_preferences"] if isinstance(result["node_preferences"], dict) else {}
    target_node_count = node_preferences.get("target_node_count", 8)
    try:
        target_node_count = int(target_node_count)
    except Exception:
        target_node_count = 8
    node_preferences["target_node_count"] = max(5, min(MAX_NODE_LIMIT, target_node_count))
    node_preferences.setdefault("need_private_kb", False)
    node_preferences.setdefault("need_code_node", False)
    node_preferences.setdefault("need_tools", False)
    node_preferences.setdefault("need_branching", False)
    result["node_preferences"] = node_preferences

    runtime_config = result["runtime_config"] if isinstance(result["runtime_config"], dict) else {}
    runtime_config.setdefault("model_tier", DEEPSEEK_MODEL)
    runtime_config.setdefault("allow_autofix_ifelse", DEFAULT_ALLOW_AUTOFIX_IFELSE)
    runtime_config.setdefault("allow_autowrap_fail_branch", DEFAULT_ALLOW_AUTOWRAP_FAIL_BRANCH)
    runtime_config.setdefault("max_fail_branch_nodes", DEFAULT_MAX_FAIL_BRANCH_NODES)
    result["runtime_config"] = runtime_config

    if not isinstance(result["constraints"], list):
        result["constraints"] = []

    return result


def _estimate_complexity_level(user_input: str, requirement: dict) -> str:
    score = 0
    text = user_input.lower()
    if len(user_input) > 120:
        score += 1
    if any(k in text for k in ["分支", "如果", "判断", "并行", "多工具", "复杂"]):
        score += 2

    caps = requirement.get("capabilities", [])
    for cap in ("retrieval", "private_kb", "tool_call", "code_execution", "branching"):
        if cap in caps:
            score += 1

    target = requirement.get("node_preferences", {}).get("target_node_count", 8)
    if isinstance(target, int) and target >= 10:
        score += 1

    return "complex" if score >= 3 else "simple"


def _candidate_count_for_level(level: str) -> int:
    return 3 if level == "complex" else 1


def llm_structure_requirement_v2(user_input: str) -> dict:
    if not model_ready():
        raise ValueError("MODEL_UNAVAILABLE")

    system_prompt = """
你是工作流需求结构化助手。输出必须是 JSON。
不要输出 markdown，不要输出解释。
字段必须包含：
app_name, description, scene, user_goal, inputs, output_contract, capabilities, node_preferences, runtime_config, constraints

scene 允许值：
summary, translation, qa, web_summary, generic

capabilities 允许值：
input_check, intent_analysis, planning, retrieval, code_execution, tool_call, branching, generation, optimization, formatting, multi_title, private_kb

inputs 每项字段：
name, label, type(text|paragraph|file), required

node_preferences 字段：
target_node_count, need_private_kb, need_code_node, need_tools, need_branching
"""

    content = call_llm_chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        temperature=0,
    )
    parsed = _safe_json_load_dict(content)
    return _normalize_requirement_v2(parsed, user_input)


def llm_plan_workflow_candidate_v2(requirement: dict, temperature: float = 0.25) -> dict:
    if not model_ready():
        raise ValueError("MODEL_UNAVAILABLE")

    planner_prompt = f"""
你是工作流拓扑规划器。根据 requirement 生成 workflow spec，返回 JSON。
禁止输出 markdown 或解释。

支持的节点类型：
{sorted(list(SUPPORTED_STEP_TYPES))}

输出 JSON 字段：
workflow_name, description, scene, inputs, output_contract, steps, edges

约束：
1) 必须包含一个 start 节点和一个 answer 节点。图必须连通，且逻辑严谨、符合实际业务需求。
2) edges 里的 source/target 必须引用 steps 里的 id。避免生成无意义的悬空节点。
2.1) ifelse 的分支连边用 edges[].branch 表达，branch 值应与 steps[].config.cases[].id 对齐
2.2) 默认不要使用失败兜底。仅当确有必要且风险极高时，才允许在最多 1 个 code/tool 节点上设置 steps[].config.error_strategy="fail-branch"，并且必须同时提供两条出边（edges[].source_handle=success-branch 与 fail-branch）。除该节点外不要再出现 fail-branch。
2.3) 若步骤中包含 llm_plan 且后面存在 ifelse_route，请让 llm_plan 输出可稳定匹配的 ROUTE=knowledge/compute/tool/direct 标记
3) steps 至少 3 个，最多 {MAX_NODE_LIMIT} 个。请保持拓扑结构简单清晰。
4) 如使用 tool 节点，config.url 只能是以下主机之一：{sorted(list(SAFE_TOOL_HOSTS))}
5) tool 节点 config 建议包含：method/url/headers/body/variables
6) code 节点 config 建议包含：language/script/example_key/variables
7) code.example_key 可选值：{sorted(list(CODE_TEMPLATE_LIBRARY.keys()))}
8) 不要把所有逻辑都压成 llm，合理分配给 knowledge_retrieval / code / tool / ifelse。
9) 当存在多分支汇合时，使用 variable_aggregator 做汇合，再连接到后续节点。
10) 当使用 code 节点时，必须通过 variables 声明前置依赖，并在 script 中引用。

【节点与连边配置格式示例 (仅为局部片段，请根据实际需求生成完整流程)】:
{{
  "workflow_name": "根据需求命名",
  "steps": [
    {{"id": "start", "type": "start", "title": "开始"}},
    {{"id": "code_1", "type": "code", "title": "数据处理", "config": {{"variables": [{{"variable": "input", "value_selector": ["start", "input"]}}]}}}},
    {{"id": "ifelse_1", "type": "ifelse", "title": "分支判断", "config": {{"cases": [{{"id": "case_1", "logical_operator": "and", "conditions": []}}]}}}}
  ],
  "edges": [
    {{"source": "start", "target": "code_1"}},
    {{"source": "code_1", "target": "ifelse_1"}}
  ]
}}

requirement:
{json.dumps(requirement, ensure_ascii=False)}
"""

    content = call_llm_chat(
        messages=[{"role": "system", "content": planner_prompt}],
        temperature=temperature,
    )
    parsed = _safe_json_load_dict(content)
    parsed.setdefault("workflow_name", requirement.get("app_name", "通用工作流"))
    parsed.setdefault("description", requirement.get("description", "模型规划结果"))
    parsed["scene"] = _coerce_scene(parsed.get("scene", requirement.get("scene", "generic")))
    parsed.setdefault("inputs", requirement.get("inputs", []))
    parsed.setdefault("output_contract", requirement.get("output_contract", {}))
    parsed.setdefault("steps", [])
    parsed.setdefault("edges", [])
    return parsed


def llm_repair_workflow_spec_v2(spec: dict, errors: list[str], requirement: dict) -> dict:
    if not model_ready():
        raise ValueError("MODEL_UNAVAILABLE")
    system_prompt = f"""
你是工作流修复器。你会收到一个存在结构错误的 workflow spec。
仅输出修复后的 JSON，不要输出解释。

支持节点类型：{sorted(list(SUPPORTED_STEP_TYPES))}
错误列表：{json.dumps(errors, ensure_ascii=False)}
需求：{json.dumps(requirement, ensure_ascii=False)}
原始 spec：{json.dumps(spec, ensure_ascii=False)}
"""
    content = call_llm_chat(
        messages=[{"role": "system", "content": system_prompt}],
        temperature=0,
    )
    return _safe_json_load_dict(content)


def _score_candidate_v2(spec: dict, requirement: dict, validation: dict) -> float:
    score = 0.0
    stats = validation.get("stats", {})
    type_counts = stats.get("type_counts", {})
    total_nodes = stats.get("total_nodes", 0)

    if validation.get("ok"):
        score += 40
    else:
        score -= 80

    caps = set(requirement.get("capabilities", []))
    if "retrieval" in caps or "private_kb" in caps:
        score += 10 if type_counts.get("knowledge_retrieval", 0) > 0 else -8
    if "code_execution" in caps:
        score += 10 if type_counts.get("code", 0) > 0 else -8
    if "tool_call" in caps:
        score += 10 if type_counts.get("tool", 0) > 0 else -8
    if "branching" in caps:
        score += 8 if type_counts.get("ifelse", 0) > 0 else -6

    if "branching" in caps:
        score += min(int(type_counts.get("variable_aggregator", 0) or 0), 2) * 3

    unique_types = len([k for k, v in type_counts.items() if v > 0])
    score += min(unique_types, 6) * 2.5
    score += stats.get("non_llm_node_ratio", 0.0) * 10
    if stats.get("has_path_start_to_answer"):
        score += 15

    if isinstance(spec, dict) and isinstance(spec.get("edges"), list):
        fail_branch_edges = [
            e for e in spec.get("edges", [])
            if isinstance(e, dict) and str(e.get("source_handle") or "") in {"fail-branch", "success-branch"}
        ]
        score += min(len(fail_branch_edges), 2) * 0.5

    target = requirement.get("node_preferences", {}).get("target_node_count", 8)
    if isinstance(target, int):
        score -= abs(total_nodes - target) * 1.2

    score -= len(validation.get("warnings", [])) * 0.8
    meta = spec.get("meta", {}) if isinstance(spec, dict) else {}
    autofix_count = int(meta.get("autofix_warnings", 0) or 0)
    if autofix_count == 0:
        score += 3
    else:
        score -= min(autofix_count, 8) * 1.5
    return round(score, 3)


def _build_candidate_brief(candidate_id: str, score: float, validation: dict) -> dict:
    return {
        "id": candidate_id,
        "score": score,
        "type_stats": validation.get("stats", {}).get("type_counts", {}),
        "non_llm_node_ratio": validation.get("stats", {}).get("non_llm_node_ratio", 0),
        "ok": validation.get("ok", False),
        "warnings": validation.get("warnings", []),
    }

def analyze_with_llm_v2(user_input: str) -> dict:
    started = time.time()
    _refresh_model_runtime(force=True)
    active_model = MODEL_RUNTIME.get("active_model") or "unknown"
    active_provider = MODEL_RUNTIME.get("active_provider") or "unknown"
    requirement = llm_structure_requirement_v2(user_input)
    level = _estimate_complexity_level(user_input, requirement)
    budget_level = (requirement.get("runtime_config", {}) or {}).get("budget_level", "balanced")
    candidate_count = _candidate_count_for_level(level)
    if budget_level == "low":
        candidate_count = 1
    elif budget_level == "high" and level == "complex":
        candidate_count = min(3, candidate_count + 1)
    temperatures = [0.2, 0.45, 0.65]
    latency_budget_seconds = 8 if level == "simple" else 15

    candidates = []
    selected_validation = None

    for idx in range(candidate_count):
        if idx > 0 and (time.time() - started) >= latency_budget_seconds:
            break
        candidate_id = f"cand_{idx + 1}"
        repair_rounds = 0
        fix_warnings: list[str] = []

        raw_spec = llm_plan_workflow_candidate_v2(requirement, temperature=temperatures[min(idx, len(temperatures) - 1)])
        fixed_spec, fix_warnings = deterministic_fix_workflow_spec_v2(raw_spec)
        normalized_spec, normalize_warnings = normalize_workflow_spec_v2(fixed_spec, requirement)
        validation = validate_workflow_spec_v2(normalized_spec)

        if not validation["ok"]:
            for _ in range(2):
                repaired = llm_repair_workflow_spec_v2(normalized_spec, validation["errors"], requirement)
                fixed_spec, more_fix_warnings = deterministic_fix_workflow_spec_v2(repaired)
                fix_warnings.extend(more_fix_warnings)
                normalized_spec, more_normalize_warnings = normalize_workflow_spec_v2(fixed_spec, requirement)
                normalize_warnings.extend(more_normalize_warnings)
                validation = validate_workflow_spec_v2(normalized_spec)
                repair_rounds += 1
                if validation["ok"]:
                    break

        validation["warnings"] = validation.get("warnings", []) + fix_warnings + normalize_warnings
        score = _score_candidate_v2(normalized_spec, requirement, validation)

        candidates.append({
            "id": candidate_id,
            "spec": normalized_spec,
            "validation": validation,
            "score": score,
            "repair_rounds": repair_rounds,
        })

    ok_candidates = [c for c in candidates if c.get("validation", {}).get("ok")]
    if ok_candidates:
        selected = max(ok_candidates, key=lambda c: c["score"])
    else:
        selected = max(candidates, key=lambda c: c["score"])
    selected_validation = selected["validation"]

    selected_spec = copy.deepcopy(selected["spec"])
    selected_spec.setdefault("meta", {})
    selected_spec["meta"].update({
        "planning_mode": PLANNING_MODE,
        "model": active_model,
        "provider": active_provider,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "score": selected["score"],
        "selected_candidate_id": selected["id"],
        "complexity_level": level,
        "candidate_count": candidate_count,
    })
    selected_spec["requirement_meta"] = requirement

    candidates_brief = [
        _build_candidate_brief(c["id"], c["score"], c["validation"])
        for c in candidates
    ]

    artifact_payload = {
        "timestamp": datetime.now().isoformat(),
        "model_name": active_model,
        "provider": active_provider,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "requirement": requirement,
        "candidate_scores": [
            {
                "id": c["id"],
                "score": c["score"],
                "ok": c["validation"].get("ok", False),
                "warnings": c["validation"].get("warnings", []),
                "stats": c["validation"].get("stats", {}),
                "repair_rounds": c["repair_rounds"],
            }
            for c in candidates
        ],
        "selected_candidate_id": selected["id"],
        "selected_spec": selected_spec,
    }
    artifact_id = _save_artifact(artifact_payload)

    return {
        "requirement": requirement,
        "selected_spec": selected_spec,
        "candidates_brief": candidates_brief,
        "selected_candidate_id": selected["id"],
        "validation_warnings": selected_validation.get("warnings", []),
        "repair_rounds": selected["repair_rounds"],
        "artifact_id": artifact_id,
        "selected_validation": selected_validation,
    }
