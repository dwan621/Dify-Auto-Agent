"""Legacy functions still wired into active routes. Isolated for later migration."""
import copy
import re
from utils import MAX_NODE_LIMIT
from spec_validation import validate_workflow_spec_v2

SCENE_CAPABILITY_DEFAULTS = {
    "summary": {
        "capabilities": [
            "intent_analysis",
            "generation",
            "formatting"
        ],
        "extra_inputs": [
            {"name": "content", "label": "原始内容", "type": "paragraph", "required": True}
        ]
    },
    "translation": {
        "capabilities": [
            "intent_analysis",
            "generation",
            "formatting"
        ],
        "extra_inputs": [
            {"name": "source_text", "label": "原文", "type": "paragraph", "required": True},
            {"name": "target_language", "label": "目标语言", "type": "text", "required": True}
        ]
    }
}


def _extract_selection_features(requirement: dict) -> dict[str, bool]:
    text_parts = [
        str(requirement.get("user_goal", "")),
        str(requirement.get("description", "")),
    ]
    for c in requirement.get("constraints", []) if isinstance(requirement.get("constraints"), list) else []:
        text_parts.append(str(c))
    joined = " ".join(text_parts).lower()
    caps = requirement.get("capabilities", []) if isinstance(requirement.get("capabilities"), list) else []
    return {
        "mentions_kb": ("retrieval" in caps or "private_kb" in caps) or any(k in joined for k in ["知识库", "文档", "资料", "检索", "内部规范", "reference", "retrieve"]),
        "mentions_tool": ("tool_call" in caps) or any(k in joined for k in ["接口", "api", "http", "实时", "网页", "抓取", "web"]),
        "mentions_code": ("code_execution" in caps) or any(k in joined for k in ["计算", "转换", "清洗", "解析", "json", "yaml", "正则", "统计", "代码"]),
        "needs_routing": ("branching" in caps) or any(k in joined for k in ["分支", "路由", "条件", "if", "switch", "多路径"]),
    }



def choose_execution_nodes(
    need_private_kb: bool,
    need_code_node: bool,
    need_tools: bool,
    target_node_count: int,
    max_exec_nodes: int | None = None,
    requirement: dict | None = None,
) -> list[str]:
    """
    根据预算决定保留哪些执行节点。
    默认优先级：
    1. 知识库
    2. 代码
    3. 工具

    max_exec_nodes 如果传入，就直接按预算裁剪。
    """

    candidates: list[str] = []
    if need_private_kb:
        candidates.append("kb_retrieval")
    if need_code_node:
        candidates.append("code_exec")
    if need_tools:
        candidates.append("tool_call")

    score_map = {"kb_retrieval": 0.0, "code_exec": 0.0, "tool_call": 0.0}
    if need_private_kb:
        score_map["kb_retrieval"] += 1.0
    if need_code_node:
        score_map["code_exec"] += 1.0
    if need_tools:
        score_map["tool_call"] += 1.0

    features = _extract_selection_features(requirement or {})
    if features["mentions_kb"]:
        score_map["kb_retrieval"] += 1.5
    if features["mentions_code"]:
        score_map["code_exec"] += 1.5
    if features["mentions_tool"]:
        score_map["tool_call"] += 1.5

    scene = requirement.get("scene", "generic") if requirement else "generic"
    if scene == "qa":
        score_map["kb_retrieval"] += 3.0
        score_map["tool_call"] += 1.0
    elif scene in ["data_analysis", "summary"]:
        score_map["code_exec"] += 3.0
        score_map["tool_call"] += 1.0
    elif scene == "web_summary":
        score_map["tool_call"] += 3.0

    priority = {"kb_retrieval": 0, "code_exec": 1, "tool_call": 2}
    ranked = sorted(candidates, key=lambda n: (-score_map.get(n, 0), priority.get(n, 99)))

    if max_exec_nodes is not None:
        return ranked[:max(0, max_exec_nodes)]

    if target_node_count <= 6:
        return ranked[:1]
    if target_node_count == 7:
        return ranked[:2]
    return ranked[:2]



def normalize_output_contract(scene: str, output_contract: dict | None) -> dict:
    if not isinstance(output_contract, dict):
        output_contract = {}

    sections = output_contract.get("sections")

    # 只有当 sections 是“由 dict 组成的 list”时，才直接使用
    if isinstance(sections, list) and sections and all(isinstance(sec, dict) for sec in sections):
        normalized_sections = []
        for sec in sections:
            normalized_sections.append({
                "key": sec.get("key") or sec.get("label") or "field",
                "label": sec.get("label") or sec.get("key") or "结果项"
            })
        return {
            "sections": normalized_sections
        }
    if isinstance(sections, list) and sections and all(isinstance(sec, str) for sec in sections):
        return {
            "sections": [
                {"key": f"field_{idx+1}", "label": sec.strip() or f"结果项{idx+1}"}
                for idx, sec in enumerate(sections)
            ]
        }

    if scene == "summary":
        return {
            "sections": [
                {"key": "summary", "label": "一句话总结"},
                {"key": "highlights", "label": "核心要点"},
                {"key": "advice", "label": "行动建议"}
            ]
        }

    if scene == "translation":
        return {
            "sections": [
                {"key": "source", "label": "原文"},
                {"key": "translated", "label": "译文"},
                {"key": "notes", "label": "表达说明"}
            ]
        }

    return {
        "sections": [
            {"key": "final_result", "label": "最终结果"}
        ]
    }


def build_formatting_prompt(scene: str, output_contract: dict) -> str:
    contract = normalize_output_contract(scene, output_contract)
    sections = contract.get("sections", [])

    if not sections:
        return "请把最终结果整理成清晰、可直接交付的固定格式输出，不要输出解释。"

    lines = ["请把结果整理成固定结构输出："]
    for sec in sections:
        label = sec.get("label") or sec.get("key") or "结果项"
        lines.append(f"【{label}】")

    lines.append("不要输出解释。")
    return "\n".join(lines)



def build_output_template(scene: str, output_contract: dict) -> str:
    contract = normalize_output_contract(scene, output_contract)
    sections = contract.get("sections", [])

    if not sections:
        return "【最终结果】\n{{ arg1 }}"

    lines = []
    for sec in sections:
        label = sec.get("label") or sec.get("key") or "结果项"
        lines.append(f"【{label}】")
        lines.append("{{ arg1 }}")
        lines.append("")

    return "\n".join(lines).strip()



def synthesize_workflow_spec(requirement: dict) -> dict:
    scene = requirement.get("scene", "generic")
    app_name = requirement.get("app_name", "通用工作流")
    description = requirement.get("description", "由规则引擎生成的工作流")
    inputs = requirement.get("inputs", [])
    capabilities = requirement.get("capabilities", [])
    raw_output_contract = requirement.get("output_contract", {})
    output_contract = normalize_output_contract(scene, raw_output_contract)
    node_preferences = requirement.get("node_preferences", {}) or {}
    scene_defaults = SCENE_CAPABILITY_DEFAULTS.get(scene, {})
    default_caps = scene_defaults.get("capabilities", [])
    default_inputs = scene_defaults.get("extra_inputs", [])

    if not inputs:
        if default_inputs:
            inputs = default_inputs
        else:
            inputs = [
                {
                    "name": "user_request",
                    "label": "用户输入",
                    "type": "paragraph",
                    "required": True
                }
            ]

    capabilities = list(dict.fromkeys(default_caps + capabilities))

    target_node_count = int(node_preferences.get("target_node_count", 8))
    target_node_count = max(5, min(8, target_node_count))

    need_private_kb = bool(
        node_preferences.get("need_private_kb", False)
        or "private_kb" in capabilities
        or "retrieval" in capabilities
    )
    need_code_node = bool(
        node_preferences.get("need_code_node", False)
        or "code_execution" in capabilities
    )
    need_tools = bool(
        node_preferences.get("need_tools", False)
        or "tool_call" in capabilities
    )
    explicit_branching = bool(
        node_preferences.get("need_branching", False)
        or "branching" in capabilities
    )

    has_real_branch_targets = bool(need_private_kb or need_code_node or need_tools)

    steps = []
    edges = []

    def add_step(step_id, step_type, title, prompt=None, config=None):
        step = {
            "id": step_id,
            "type": step_type,
            "title": title
        }
        if prompt:
            step["prompt"] = prompt
        if config:
            step["config"] = config
        steps.append(step)

    # ===== 先按预算规划 =====
    # 固定主链：start + llm_intent + llm_plan + llm_generate + answer = 5
    base_count = 5
    pre_branch_enabled = bool(explicit_branching and has_real_branch_targets)
    branch_count = 1 if pre_branch_enabled else 0
    remaining_slots = target_node_count - base_count - branch_count
    remaining_slots = max(0, remaining_slots)

    # 优先给执行节点预算
    selected_exec_nodes = choose_execution_nodes(
        need_private_kb=need_private_kb,
        need_code_node=need_code_node,
        need_tools=need_tools,
        target_node_count=target_node_count,
        max_exec_nodes=remaining_slots,
        requirement=requirement,
    )
    remaining_slots -= len(selected_exec_nodes)

    # 分支只在显式需要且确实存在多执行目标时启用，避免无意义 ifelse
    need_branching = bool(explicit_branching and len(selected_exec_nodes) >= 2)
    if pre_branch_enabled and (not need_branching):
        remaining_slots += 1

    # 再决定是否保留 input_check / review / template
    add_input_check = False
    add_review = False
    add_template = False

    if remaining_slots >= 1 and "input_check" in capabilities and not need_branching:
        add_input_check = True
        remaining_slots -= 1

    if remaining_slots >= 1 and "optimization" in capabilities and not need_branching:
        add_review = True
        remaining_slots -= 1

    if remaining_slots >= 1 and "formatting" in capabilities and not need_branching:
        add_template = True
        remaining_slots -= 1

    # ===== 开始建节点 =====
    add_step("start", "start", "开始")

    if add_input_check:
        add_step(
            "llm_input_check",
            "llm",
            "输入校验",
            "请检查用户输入是否完整、明确、可执行。如信息不足，请指出缺失项；如信息充分，请输出“输入通过”。"
        )

    add_step(
        "llm_intent",
        "llm",
        "需求理解",
        "请提取任务目标、输入变量、输出形式、关键约束、风险点和推荐执行路径。"
    )

    add_step(
        "llm_plan",
        "llm",
        "执行规划",
        "请基于需求理解结果规划执行路径，只输出一行路由标记：ROUTE=knowledge 或 ROUTE=compute 或 ROUTE=tool 或 ROUTE=direct。"
    )

    if need_branching:
        add_step(
            "ifelse_route",
            "ifelse",
            "执行路由",
            config={
                "mode": "branching",
                "cases": [
                    {"id": "knowledge", "label": "知识库路径"},
                    {"id": "compute", "label": "代码路径"},
                    {"id": "tool", "label": "工具路径"},
                    {"id": "direct", "label": "直接生成路径"}
                ]
            }
        )

    if "kb_retrieval" in selected_exec_nodes:
        add_step(
            "kb_retrieval",
            "knowledge_retrieval",
            "知识库检索",
            config={
                "query_source": "user_input",
                "kb_mode": "manual_or_auto"
            }
        )

    if "code_exec" in selected_exec_nodes:
        add_step(
            "code_exec",
            "code",
            "代码处理",
            prompt="请对结构化内容进行计算、清洗、转换或规则处理。"
        )

    if "tool_call" in selected_exec_nodes:
        add_step(
            "tool_call",
            "tool",
            "工具调用",
            config={
                "tools": ["web_search", "calculator", "http"]
            }
        )

    add_step(
        "llm_generate",
        "llm",
        "结果生成",
        "请综合前面步骤的输入与中间结果，生成最终可交付内容。"
    )

    if add_review:
        add_step(
            "llm_review",
            "llm",
            "结果优化",
            "请检查结果是否完整、清晰、格式正确，并输出优化后的最终版本。"
        )

    if add_template:
        add_step(
            "template_output",
            "template",
            "格式输出",
            config={"template_mode": "simple"}
        )

    add_step("answer", "answer", "直接回复")

    # ===== 连边 =====
    existing_ids = {s["id"] for s in steps}

    ordered_main = ["start"]
    if "llm_input_check" in existing_ids:
        ordered_main.append("llm_input_check")
    ordered_main.extend(["llm_intent", "llm_plan"])

    for i in range(len(ordered_main) - 1):
        edges.append({
            "source": ordered_main[i],
            "target": ordered_main[i + 1]
        })

    current_tail = ordered_main[-1]

    if "ifelse_route" in existing_ids:
        edges.append({
            "source": current_tail,
            "target": "ifelse_route"
        })

        route_map = []
        if "kb_retrieval" in existing_ids:
            route_map.append(("knowledge", "kb_retrieval"))
        if "code_exec" in existing_ids:
            route_map.append(("compute", "code_exec"))
        if "tool_call" in existing_ids:
            route_map.append(("tool", "tool_call"))

        if route_map:
            for branch_name, target_id in route_map:
                edges.append({
                    "source": "ifelse_route",
                    "target": target_id,
                    "branch": branch_name
                })
                edges.append({
                    "source": target_id,
                    "target": "llm_generate"
                })

            edges.append({
                "source": "ifelse_route",
                "target": "llm_generate",
                "branch": "direct"
            })
        else:
            edges.append({
                "source": "ifelse_route",
                "target": "llm_generate",
                "branch": "direct"
            })
    else:
        if "kb_retrieval" in existing_ids:
            edges.append({"source": current_tail, "target": "kb_retrieval"})
            current_tail = "kb_retrieval"
        if "code_exec" in existing_ids:
            edges.append({"source": current_tail, "target": "code_exec"})
            current_tail = "code_exec"
        if "tool_call" in existing_ids:
            edges.append({"source": current_tail, "target": "tool_call"})
            current_tail = "tool_call"

        edges.append({
            "source": current_tail,
            "target": "llm_generate"
        })

    final_tail = "llm_generate"

    if "llm_review" in existing_ids:
        edges.append({
            "source": final_tail,
            "target": "llm_review"
        })
        final_tail = "llm_review"

    if "template_output" in existing_ids:
        edges.append({
            "source": final_tail,
            "target": "template_output"
        })
        final_tail = "template_output"

    edges.append({
        "source": final_tail,
        "target": "answer"
    })

    return {
        "workflow_name": app_name,
        "description": description,
        "scene": scene,
        "output_contract": output_contract,
        "inputs": inputs,
        "steps": steps,
        "edges": edges,
        "requirement_meta": requirement
    }


def _dedup_edges(edges: list[dict]) -> list[dict]:
    deduped = []
    seen = set()
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        key = (edge.get("source"), edge.get("target"), edge.get("branch"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(edge)
    return deduped



def _prune_exec_nodes(spec: dict, max_exec_nodes: int | None, budget_level: str | None) -> dict:
    if not isinstance(spec, dict):
        return spec
    if not isinstance(spec.get("steps"), list) or not isinstance(spec.get("edges"), list):
        return spec

    budget_map = {"low": 1, "medium": 2, "balanced": 2, "high": 3}
    cap = max_exec_nodes
    if cap is None and budget_level in budget_map:
        cap = budget_map[budget_level]
    if cap is None:
        return spec

    cap = max(0, int(cap))
    execution_types = {"knowledge_retrieval", "code", "tool"}
    steps = copy.deepcopy(spec["steps"])
    edges = copy.deepcopy(spec["edges"])
    priority = {"knowledge_retrieval": 0, "code": 1, "tool": 2}

    exec_steps = [s for s in steps if s.get("type") in execution_types]
    if len(exec_steps) <= cap:
        return spec

    ranked_exec = sorted(exec_steps, key=lambda s: (priority.get(s.get("type"), 99), steps.index(s)))
    keep_ids = {s.get("id") for s in ranked_exec[:cap] if s.get("id")}
    remove_ids = {s.get("id") for s in exec_steps if s.get("id") not in keep_ids}

    if not remove_ids:
        return spec

    for rid in remove_ids:
        incoming = [e for e in edges if e.get("target") == rid]
        outgoing = [e for e in edges if e.get("source") == rid]
        for inc in incoming:
            for out in outgoing:
                if inc.get("source") == out.get("target"):
                    continue
                bridged = {"source": inc.get("source"), "target": out.get("target")}
                if inc.get("branch"):
                    bridged["branch"] = inc.get("branch")
                edges.append(bridged)

    spec["steps"] = [s for s in steps if s.get("id") not in remove_ids]
    spec["edges"] = _dedup_edges([
        e for e in edges
        if e.get("source") not in remove_ids and e.get("target") not in remove_ids
    ])
    spec.setdefault("meta", {})
    spec["meta"]["budget_level"] = budget_level or spec["meta"].get("budget_level", "balanced")
    spec["meta"]["max_exec_nodes"] = cap
    spec["meta"]["pruned_exec_nodes"] = sorted(list(remove_ids))
    return spec



def apply_user_config_to_spec(spec: dict, data: dict) -> dict:
    spec = copy.deepcopy(spec)

    app_name = (data.get("app_name") or "").strip()
    description = (data.get("description") or "").strip()
    answers = data.get("answers", []) or []

    if app_name:
        spec["workflow_name"] = app_name
    if description:
        spec["description"] = description

    answer_text = "\n".join(str(x).strip() for x in answers if str(x).strip())

    target_node_count = None
    enable_kb = None
    enable_code = None
    enable_tools = None
    enable_branching = None
    max_exec_nodes = data.get("max_exec_nodes")
    budget_level = str(data.get("budget_level", "")).strip().lower() or None

    m = re.search(r"节点数\s*[=:：]\s*(\d{1,2})", answer_text)
    if m:
        target_node_count = max(5, min(MAX_NODE_LIMIT, int(m.group(1))))

    if re.search(r"启用知识库\s*[=:：]\s*(是|true|yes)", answer_text, re.I):
        enable_kb = True
    elif re.search(r"启用知识库\s*[=:：]\s*(否|false|no)", answer_text, re.I):
        enable_kb = False

    if re.search(r"启用代码节点\s*[=:：]\s*(是|true|yes)", answer_text, re.I):
        enable_code = True
    elif re.search(r"启用代码节点\s*[=:：]\s*(否|false|no)", answer_text, re.I):
        enable_code = False

    if re.search(r"启用工具调用\s*[=:：]\s*(是|true|yes)", answer_text, re.I):
        enable_tools = True
    elif re.search(r"启用工具调用\s*[=:：]\s*(否|false|no)", answer_text, re.I):
        enable_tools = False

    if re.search(r"启用分支\s*[=:：]\s*(是|true|yes)", answer_text, re.I):
        enable_branching = True
    elif re.search(r"启用分支\s*[=:：]\s*(否|false|no)", answer_text, re.I):
        enable_branching = False

    requirement = spec.get("requirement_meta", {})
    node_preferences = requirement.get("node_preferences", {})

    if target_node_count is not None:
        node_preferences["target_node_count"] = target_node_count
    if enable_kb is not None:
        node_preferences["need_private_kb"] = enable_kb
    if enable_code is not None:
        node_preferences["need_code_node"] = enable_code
    if enable_tools is not None:
        node_preferences["need_tools"] = enable_tools
    if enable_branching is not None:
        node_preferences["need_branching"] = enable_branching

    requirement["node_preferences"] = node_preferences
    runtime_config = requirement.get("runtime_config", {}) if isinstance(requirement.get("runtime_config"), dict) else {}
    if budget_level:
        runtime_config["budget_level"] = budget_level
    requirement["runtime_config"] = runtime_config
    spec["requirement_meta"] = requirement
    # v2 mode: keep model-generated topology; only fall back to rule synthesis when spec is empty.
    has_topology = isinstance(spec.get("steps"), list) and isinstance(spec.get("edges"), list) and spec.get("steps")
    if has_topology:
        return _prune_exec_nodes(spec, max_exec_nodes=max_exec_nodes, budget_level=budget_level)

    synthesized = synthesize_workflow_spec(requirement)
    return _prune_exec_nodes(synthesized, max_exec_nodes=max_exec_nodes, budget_level=budget_level)



def validate_workflow_spec(spec: dict):
    validation = validate_workflow_spec_v2(spec, MAX_NODE_LIMIT)
    if validation["ok"]:
        return True, ""
    if validation["errors"]:
        return False, "; ".join(validation["errors"])
    return False, "workflow spec validation failed"



def schema_self_check() -> bool:
    sample = {
        "workflow_name": "self-check",
        "description": "schema sanity",
        "scene": "generic",
        "steps": [
            {"id": "start", "type": "start", "title": "start"},
            {"id": "planner", "type": "llm", "title": "planner", "prompt": "test"},
            {"id": "answer", "type": "answer", "title": "answer"},
        ],
        "edges": [
            {"source": "start", "target": "planner"},
            {"source": "planner", "target": "answer"},
        ],
    }
    return validate_workflow_spec_v2(sample, MAX_NODE_LIMIT).get("ok", False)



def build_preview_from_spec(spec: dict) -> dict:
    nodes = []
    for step in spec.get("steps", []):
        title = step.get("title") or step.get("id") or "step"
        step_type = step.get("type", "unknown")
        nodes.append(f"{title} ({step_type})")

    output_contract = spec.get("output_contract", {}) or {}
    if not isinstance(output_contract, dict):
        output_contract = {}
    sections = output_contract.get("sections", [])
    output_sections = []

    for sec in sections:
        if isinstance(sec, dict):
            label = sec.get("label") or sec.get("key") or "结果项"
        else:
            label = str(sec).strip() or "结果项"
        output_sections.append(label)

    return {
        "scene": spec.get("workflow_name", "通用工作流"),
        "nodes": nodes,
        "output_sections": output_sections
    }



