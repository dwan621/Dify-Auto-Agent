from utils import MAX_NODE_LIMIT, SUPPORTED_STEP_TYPES, _tool_url_is_safe, _tool_headers_are_safe


def _has_path(start_ids: list[str], answer_ids: list[str], edges: list[dict]) -> bool:
    if not start_ids or not answer_ids:
        return False
    adj: dict[str, list[str]] = {}
    for edge in edges:
        adj.setdefault(edge["source"], []).append(edge["target"])
    target_set = set(answer_ids)
    stack = list(start_ids)
    visited = set()
    while stack:
        node = stack.pop()
        if node in target_set:
            return True
        if node in visited:
            continue
        visited.add(node)
        stack.extend(adj.get(node, []))
    return False


def _has_cycle(step_ids: set[str], edges: list[dict]) -> bool:
    adj: dict[str, list[str]] = {sid: [] for sid in step_ids}
    for edge in edges:
        adj.setdefault(edge["source"], []).append(edge["target"])
    color: dict[str, int] = {sid: 0 for sid in step_ids}

    def dfs(node: str) -> bool:
        color[node] = 1
        for nxt in adj.get(node, []):
            if color.get(nxt, 0) == 1:
                return True
            if color.get(nxt, 0) == 0 and dfs(nxt):
                return True
        color[node] = 2
        return False

    for sid in step_ids:
        if color[sid] == 0 and dfs(sid):
            return True
    return False


def validate_workflow_spec_v2(spec: dict, max_nodes: int = MAX_NODE_LIMIT) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    type_counts: dict[str, int] = {}

    if not isinstance(spec, dict):
        return {"ok": False, "errors": ["spec 不是对象"], "warnings": [], "stats": {}}

    steps = spec.get("steps", [])
    edges = spec.get("edges", [])

    if not isinstance(steps, list) or not steps:
        errors.append("steps 不能为空")
        steps = []
    if not isinstance(edges, list):
        errors.append("edges 必须是数组")
        edges = []

    if len(steps) > max_nodes:
        errors.append(f"节点数超限: {len(steps)} > {max_nodes}")

    ids: list[str] = []
    step_ids: set[str] = set()
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            errors.append(f"step[{idx}] 结构非法")
            continue
        sid = step.get("id")
        stype = step.get("type")
        if not sid or not isinstance(sid, str):
            errors.append(f"step[{idx}] 缺少 id")
            continue
        if sid in step_ids:
            errors.append(f"节点 id 重复: {sid}")
            continue
        step_ids.add(sid)
        ids.append(sid)
        if stype not in SUPPORTED_STEP_TYPES:
            errors.append(f"节点 {sid} type 不支持: {stype}")
        type_counts[stype] = type_counts.get(stype, 0) + 1

        if stype == "tool":
            config = step.get("config", {}) or {}
            method = str(config.get("method", "get")).lower().strip()
            if method not in {"get", "post", "put", "delete", "patch"}:
                errors.append(f"工具节点 {sid} method 非法: {method}")
            if not _tool_url_is_safe(config.get("url", "")):
                errors.append(f"工具节点 {sid} 使用了不安全 url")
            if not _tool_headers_are_safe(config.get("headers")):
                errors.append(f"工具节点 {sid} headers 包含敏感头")
        if stype == "code":
            config = step.get("config", {}) or {}
            if isinstance(config, dict):
                language = str(config.get("language", "python3")).strip().lower()
                if language not in {"python3", "python", "javascript", "js"}:
                    warnings.append(f"代码节点 {sid} language={language} 可能不被 Dify 支持")

    start_ids = [s["id"] for s in steps if isinstance(s, dict) and s.get("type") == "start" and s.get("id")]
    answer_ids = [s["id"] for s in steps if isinstance(s, dict) and s.get("type") == "answer" and s.get("id")]
    if not start_ids:
        errors.append("缺少 start 节点")
    if not answer_ids:
        errors.append("缺少 answer 节点")
    if len(start_ids) > 1:
        warnings.append("存在多个 start 节点")
    if len(answer_ids) > 1:
        warnings.append("存在多个 answer 节点")

    step_type_map = {
        s.get("id"): s.get("type")
        for s in steps
        if isinstance(s, dict) and s.get("id")
    }
    seen_edges = set()
    valid_edges: list[dict] = []
    for idx, edge in enumerate(edges):
        if not isinstance(edge, dict):
            errors.append(f"edge[{idx}] 结构非法")
            continue
        source = edge.get("source")
        target = edge.get("target")
        if source not in step_ids or target not in step_ids:
            errors.append(f"edge[{idx}] 引用了不存在节点: {source}->{target}")
            continue
        if source == target:
            errors.append(f"edge[{idx}] source/target 不能相同: {source}")
            continue
        source_type = step_type_map.get(source)
        if source_type == "ifelse":
            if edge.get("source_handle") and not edge.get("branch"):
                errors.append(f"edge[{idx}] ifelse 源节点请使用 branch，不要使用 source_handle")
        else:
            if edge.get("branch") and not edge.get("source_handle"):
                branch = str(edge.get("branch"))
                if branch in {"success-branch", "fail-branch"}:
                    errors.append(f"edge[{idx}] 非 ifelse 节点请使用 source_handle 表达 {branch}")
                else:
                    warnings.append(f"edge[{idx}] 非 ifelse 节点存在 branch={branch}，建议改为 source_handle")
        key = (source, target, edge.get("branch"), edge.get("source_handle"))
        if key in seen_edges:
            warnings.append(f"重复 edge: {source}->{target}")
            continue
        seen_edges.add(key)
        valid_edges.append(edge)

    incoming_map: dict[str, list[dict]] = {}
    for edge in valid_edges:
        incoming_map.setdefault(edge.get("target"), []).append(edge)

    for step in steps:
        if not isinstance(step, dict):
            continue
        sid = step.get("id")
        stype = step.get("type")
        if not sid or sid not in step_ids:
            continue

        if stype == "ifelse":
            incoming = incoming_map.get(sid, [])
            if len(incoming) != 1:
                errors.append(f"ifelse 节点 {sid} 应该且只能有 1 条入边，当前 {len(incoming)}")
            cfg = step.get("config", {}) or {}
            raw_cases = cfg.get("cases", [])
            if isinstance(raw_cases, list) and raw_cases:
                case_ids = []
                for c in raw_cases:
                    if isinstance(c, dict):
                        case_id = c.get("id") or c.get("case_id")
                        if case_id:
                            case_ids.append(str(case_id))
                if case_ids:
                    outgoing = [e for e in valid_edges if e.get("source") == sid]
                    branch_set = {str(e.get("branch")) for e in outgoing if e.get("branch")}
                    for case_id in case_ids:
                        if case_id not in branch_set:
                            errors.append(f"ifelse 节点 {sid} 缺少分支连边: {case_id}")

        if stype in {"tool", "code"}:
            cfg = step.get("config", {}) or {}
            if isinstance(cfg, dict) and cfg.get("error_strategy") == "fail-branch":
                outgoing = [e for e in valid_edges if e.get("source") == sid]
                handles = {str(e.get("source_handle") or e.get("branch") or "source") for e in outgoing}
                if "success-branch" not in handles:
                    errors.append(f"{stype} 节点 {sid} error_strategy=fail-branch 但缺少 success-branch 连边")
                if "fail-branch" not in handles:
                    errors.append(f"{stype} 节点 {sid} error_strategy=fail-branch 但缺少 fail-branch 连边")

        if stype == "answer":
            incoming = incoming_map.get(sid, [])
            if len(incoming) > 1:
                errors.append(f"answer 节点 {sid} 存在多入边，需先通过 variable_aggregator 汇合")

    if step_ids and _has_cycle(step_ids, valid_edges):
        errors.append("workflow 存在循环依赖")
    if start_ids and answer_ids and not _has_path(start_ids, answer_ids, valid_edges):
        errors.append("start 到 answer 不可达")

    llm_count = type_counts.get("llm", 0)
    total = max(1, len(steps))
    non_llm_ratio = round((total - llm_count) / total, 4)
    stats = {
        "total_nodes": len(steps),
        "type_counts": type_counts,
        "non_llm_node_ratio": non_llm_ratio,
        "has_path_start_to_answer": _has_path(start_ids, answer_ids, valid_edges) if start_ids and answer_ids else False,
    }

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }
