"""Workflow spec normalization passes (v2)."""
import copy
import uuid
from utils import (
    MAX_NODE_LIMIT, SUPPORTED_STEP_TYPES, _new_id,
    DEFAULT_ALLOW_AUTOFIX_IFELSE, DEFAULT_ALLOW_AUTOWRAP_FAIL_BRANCH,
    DEFAULT_MAX_FAIL_BRANCH_NODES,
    _tool_url_is_safe, _tool_headers_are_safe,
    RUNTIME_METRICS,
)


def deterministic_fix_workflow_spec_v2(spec: dict) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    fixed = copy.deepcopy(spec if isinstance(spec, dict) else {})
    steps = fixed.get("steps", [])
    edges = fixed.get("edges", [])
    if not isinstance(steps, list):
        steps = []
    if not isinstance(edges, list):
        edges = []

    cleaned_steps = []
    seen = set()
    for step in steps:
        if not isinstance(step, dict):
            continue
        sid = step.get("id")
        stype = step.get("type")
        if not sid:
            sid = f"node_{uuid.uuid4().hex[:8]}"
            step["id"] = sid
            warnings.append(f"补全缺失 id: {sid}")
        if sid in seen:
            warnings.append(f"删除重复节点: {sid}")
            continue
        seen.add(sid)
        if stype not in SUPPORTED_STEP_TYPES:
            step["type"] = "llm"
            warnings.append(f"节点 {sid} 的非法 type 已改为 llm")
        if step["type"] == "tool":
            config = step.get("config", {}) or {}
            method = str(config.get("method", "get")).lower().strip()
            if method not in {"get", "post", "put", "delete", "patch"}:
                method = "get"
                warnings.append(f"工具节点 {sid} method 非法，已改为 get")
            config["method"] = method
            url = config.get("url", "")
            if not _tool_url_is_safe(url):
                config["url"] = "https://httpbin.org/get"
                warnings.append(f"工具节点 {sid} url 已重写为白名单地址")
            if not _tool_headers_are_safe(config.get("headers")):
                config["headers"] = ""
                warnings.append(f"工具节点 {sid} headers 含敏感字段，已清空")
            step["config"] = config
        if step["type"] == "code":
            config = step.get("config", {}) or {}
            if not isinstance(config, dict):
                config = {}
            if not config.get("script") and not config.get("example_key"):
                config["example_key"] = "clean_text"
            step["config"] = config
        cleaned_steps.append(step)
        if len(cleaned_steps) >= MAX_NODE_LIMIT:
            warnings.append("节点数超限，已裁剪到上限")
            break

    step_ids = {s["id"] for s in cleaned_steps if isinstance(s, dict) and s.get("id")}
    if not any(s.get("type") == "start" for s in cleaned_steps):
        cleaned_steps.insert(0, {"id": "start", "type": "start", "title": "开始"})
        step_ids.add("start")
        warnings.append("补充 start 节点")
    if not any(s.get("type") == "answer" for s in cleaned_steps):
        cleaned_steps.append({"id": "answer", "type": "answer", "title": "直接回复"})
        step_ids.add("answer")
        warnings.append("补充 answer 节点")
    if len(cleaned_steps) > MAX_NODE_LIMIT:
        while len(cleaned_steps) > MAX_NODE_LIMIT:
            removed = False
            for idx in range(len(cleaned_steps) - 1, -1, -1):
                t = cleaned_steps[idx].get("type") if isinstance(cleaned_steps[idx], dict) else None
                if t not in {"start", "answer"}:
                    cleaned_steps.pop(idx)
                    removed = True
                    break
            if not removed:
                break
        step_ids = {s["id"] for s in cleaned_steps if isinstance(s, dict) and s.get("id")}

    cleaned_edges = []
    seen_edge = set()
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        source = edge.get("source")
        target = edge.get("target")
        if source not in step_ids or target not in step_ids:
            continue
        key = (source, target, edge.get("branch"))
        if key in seen_edge:
            continue
        seen_edge.add(key)
        cleaned_edges.append({"source": source, "target": target, **({"branch": edge["branch"]} if edge.get("branch") else {})})

    if not cleaned_edges:
        # fallback linear chain only if edges are empty; keeps user topology otherwise.
        ids = [s["id"] for s in cleaned_steps]
        for i in range(len(ids) - 1):
            cleaned_edges.append({"source": ids[i], "target": ids[i + 1]})
        warnings.append("原始 edges 为空，已按节点顺序自动连边")

    fixed["steps"] = cleaned_steps
    fixed["edges"] = cleaned_edges
    return fixed, warnings


def _sorted_edges(edges: list[dict]) -> list[dict]:
    def key(e: dict):
        return (
            str(e.get("source") or ""),
            str(e.get("target") or ""),
            str(e.get("branch") or ""),
            str(e.get("source_handle") or ""),
        )

    return sorted([e for e in edges if isinstance(e, dict)], key=key)


def _pick_default_target_id(spec: dict) -> str | None:
    steps = spec.get("steps", []) if isinstance(spec, dict) else []
    if not isinstance(steps, list):
        return None
    existing = {s.get("id") for s in steps if isinstance(s, dict) and s.get("id")}
    for preferred in ("llm_generate", "template_output", "llm_review", "answer"):
        if preferred in existing:
            return preferred
    llm_ids = [s.get("id") for s in steps if isinstance(s, dict) and s.get("type") == "llm" and s.get("id")]
    return llm_ids[-1] if llm_ids else None


def _normalize_edge_semantics(spec: dict) -> list[str]:
    warnings: list[str] = []
    steps = spec.get("steps", [])
    edges = spec.get("edges", [])
    if not isinstance(steps, list) or not isinstance(edges, list):
        return warnings
    step_type_map = {
        s.get("id"): s.get("type")
        for s in steps
        if isinstance(s, dict) and s.get("id")
    }
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        source = edge.get("source")
        stype = step_type_map.get(source)
        branch = edge.get("branch")
        source_handle = edge.get("source_handle")
        if stype == "ifelse":
            if source_handle and (not branch):
                edge["branch"] = str(source_handle)
                edge.pop("source_handle", None)
                warnings.append(f"ifelse 边 {source}->{edge.get('target')} 使用 source_handle，已归一化为 branch")
            elif source_handle and branch and str(source_handle) != str(branch):
                edge.pop("source_handle", None)
                warnings.append(f"ifelse 边 {source}->{edge.get('target')} 的 source_handle/branch 冲突，已保留 branch")
        else:
            if branch and str(branch) in {"success-branch", "fail-branch"} and (not source_handle):
                edge["source_handle"] = str(branch)
                edge.pop("branch", None)
                warnings.append(f"节点 {source} 的 fail-branch 边已归一化到 source_handle")
    spec["edges"] = _sorted_edges(edges)
    return warnings


def _ensure_ifelse_branch_edges(spec: dict, allow_autofix: bool = False) -> list[str]:
    warnings: list[str] = []
    steps = spec.get("steps", [])
    edges = spec.get("edges", [])
    if not isinstance(steps, list) or not isinstance(edges, list):
        return warnings

    default_target = _pick_default_target_id(spec)
    if not default_target:
        return warnings

    step_ids = {s.get("id") for s in steps if isinstance(s, dict) and s.get("id")}
    for step in steps:
        if not isinstance(step, dict) or step.get("type") != "ifelse":
            continue
        sid = step.get("id")
        if not sid or sid not in step_ids:
            continue
        cfg = step.get("config", {}) or {}
        raw_cases = cfg.get("cases", [])
        if not isinstance(raw_cases, list) or not raw_cases:
            continue
        case_ids = []
        for c in raw_cases:
            if isinstance(c, dict):
                case_id = c.get("id") or c.get("case_id")
                if case_id:
                    case_ids.append(str(case_id))

        if not case_ids:
            continue

        outgoing = [e for e in edges if isinstance(e, dict) and e.get("source") == sid]
        existing_branches = {str(e.get("branch")) for e in outgoing if e.get("branch")}
        for case_id in case_ids:
            if case_id in existing_branches:
                continue
            if allow_autofix:
                edges.append({"source": sid, "target": default_target, "branch": case_id})
                warnings.append(f"ifelse {sid} 缺少分支 {case_id}，已补默认连边")
            else:
                warnings.append(f"ifelse {sid} 缺少分支 {case_id}（严格模式未自动补边）")

    spec["edges"] = _sorted_edges(edges)
    return warnings


def _prune_invalid_ifelse_outgoing_edges(spec: dict) -> list[str]:
    warnings: list[str] = []
    steps = spec.get("steps", [])
    edges = spec.get("edges", [])
    if not isinstance(steps, list) or not isinstance(edges, list):
        return warnings

    step_by_id = {s.get("id"): s for s in steps if isinstance(s, dict) and s.get("id")}
    step_type_map = {sid: step_by_id[sid].get("type") for sid in step_by_id}
    ifelse_case_map: dict[str, set[str]] = {}
    for sid, step in step_by_id.items():
        if step_type_map.get(sid) != "ifelse":
            continue
        cfg = step.get("config", {}) if isinstance(step.get("config"), dict) else {}
        raw_cases = cfg.get("cases", [])
        case_ids: set[str] = set()
        if isinstance(raw_cases, list):
            for c in raw_cases:
                if not isinstance(c, dict):
                    continue
                cid = c.get("id") or c.get("case_id")
                if cid:
                    case_ids.add(str(cid))
        ifelse_case_map[str(sid)] = case_ids

    new_edges: list[dict] = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        src = e.get("source")
        if not src or step_type_map.get(src) != "ifelse":
            new_edges.append(e)
            continue
        branch = e.get("branch")
        if not branch:
            warnings.append(f"已移除 ifelse {src} 的无 branch 出边: {src}->{e.get('target')}")
            continue
        branch = str(branch)
        case_ids = ifelse_case_map.get(str(src), set())
        if case_ids and branch not in case_ids:
            warnings.append(f"已移除 ifelse {src} 的无效分支出边 branch={branch}: {src}->{e.get('target')}")
            continue
        new_edges.append(e)

    spec["edges"] = _sorted_edges(new_edges)
    return warnings


def _insert_variable_aggregators_for_conditional_merges(spec: dict) -> list[str]:
    warnings: list[str] = []
    steps = spec.get("steps", [])
    edges = spec.get("edges", [])
    if not isinstance(steps, list) or not isinstance(edges, list):
        return warnings

    step_by_id = {s.get("id"): s for s in steps if isinstance(s, dict) and s.get("id")}
    incoming: dict[str, list[dict]] = {}
    for e in edges:
        if not isinstance(e, dict):
            continue
        tgt = e.get("target")
        if not tgt:
            continue
        incoming.setdefault(tgt, []).append(e)

    created = 0
    for target_id, inc_edges in list(incoming.items()):
        if len(inc_edges) <= 1:
            continue
        target_step = step_by_id.get(target_id)
        if not isinstance(target_step, dict):
            continue
        if target_step.get("type") not in {"llm", "template", "answer"}:
            continue
        if not any(e.get("branch") for e in inc_edges):
            continue

        agg_id = _new_id("agg")
        if len(steps) + 1 > MAX_NODE_LIMIT:
            warnings.append(f"节点数接近上限，跳过为 {target_id} 插入 variable_aggregator")
            continue
        created += 1
        step_by_id[agg_id] = {"id": agg_id, "type": "variable_aggregator", "title": "分支汇合", "config": {}}
        steps.append(step_by_id[agg_id])

        new_edges: list[dict] = []
        for e in edges:
            if not isinstance(e, dict):
                continue
            if e.get("target") == target_id:
                continue
            new_edges.append(e)

        for e in inc_edges:
            ne = {"source": e.get("source"), "target": agg_id}
            if e.get("branch"):
                ne["branch"] = e.get("branch")
            if e.get("source_handle"):
                ne["source_handle"] = e.get("source_handle")
            new_edges.append(ne)

        new_edges.append({"source": agg_id, "target": target_id})
        edges = new_edges
        warnings.append(f"检测到 {target_id} 存在多分支汇入，已插入 variable_aggregator={agg_id}")

    spec["steps"] = steps
    spec["edges"] = _sorted_edges(edges)
    if created:
        spec.setdefault("meta", {})
        spec["meta"]["inserted_aggregators"] = created
    return warnings


def _prune_fail_branch_wrappers(spec: dict) -> list[str]:
    warnings: list[str] = []
    steps = spec.get("steps", [])
    edges = spec.get("edges", [])
    if not isinstance(steps, list) or not isinstance(edges, list):
        return warnings

    step_by_id = {s.get("id"): s for s in steps if isinstance(s, dict) and s.get("id")}
    incoming: dict[str, list[dict]] = {}
    outgoing: dict[str, list[dict]] = {}
    for e in edges:
        if not isinstance(e, dict):
            continue
        src = e.get("source")
        tgt = e.get("target")
        if src:
            outgoing.setdefault(src, []).append(e)
        if tgt:
            incoming.setdefault(tgt, []).append(e)

    nodes_to_remove: set[str] = set()
    new_edges = [e for e in edges if isinstance(e, dict)]

    for step in steps:
        if not isinstance(step, dict):
            continue
        stype = step.get("type")
        if stype not in {"tool", "code"}:
            continue
        sid = step.get("id")
        if not sid:
            continue
        cfg = step.get("config", {}) if isinstance(step.get("config"), dict) else {}
        if cfg.get("error_strategy") != "fail-branch":
            continue

        outs = outgoing.get(sid, [])
        success_edge = next((e for e in outs if str(e.get("source_handle") or "") == "success-branch"), None)
        fail_edge = next((e for e in outs if str(e.get("source_handle") or "") == "fail-branch"), None)
        if not success_edge or not fail_edge:
            continue

        agg_id = success_edge.get("target")
        fallback_id = fail_edge.get("target")
        if not agg_id or not fallback_id:
            continue

        agg_step = step_by_id.get(agg_id)
        fallback_step = step_by_id.get(fallback_id)
        if not isinstance(agg_step, dict) or agg_step.get("type") != "variable_aggregator":
            continue
        if not isinstance(fallback_step, dict) or fallback_step.get("type") != "llm":
            continue

        if len(incoming.get(agg_id, [])) != 2:
            continue
        if len(incoming.get(fallback_id, [])) != 1 or incoming.get(fallback_id, [])[0].get("source") != sid:
            continue
        if len(outgoing.get(fallback_id, [])) != 1 or outgoing.get(fallback_id, [])[0].get("target") != agg_id:
            continue

        agg_outs = [e for e in outgoing.get(agg_id, []) if isinstance(e, dict) and e.get("target")]
        if not agg_outs:
            continue
        targets = [e.get("target") for e in agg_outs if e.get("target")]
        if not targets:
            continue

        fallback_prompt = str(fallback_step.get("prompt") or "").strip()
        fallback_title = str(fallback_step.get("title") or "").strip()
        if not (str(fallback_id).startswith("llm_fallback") or fallback_title == "失败兜底" or fallback_prompt.startswith("上游执行失败")):
            continue

        cfg.pop("error_strategy", None)
        step["config"] = cfg

        nodes_to_remove.add(agg_id)
        nodes_to_remove.add(fallback_id)

        new_edges = [
            e for e in new_edges
            if not (
                (e.get("source") == sid and e.get("target") in {agg_id, fallback_id})
                or (e.get("source") == fallback_id)
                or (e.get("source") == agg_id)
                or (e.get("target") in {agg_id, fallback_id})
            )
        ]
        for tid in targets:
            new_edges.append({"source": sid, "target": tid})
        warnings.append(f"已移除 {sid} 的 fail-branch 兜底链路并恢复简化连线")

    if nodes_to_remove:
        spec["steps"] = [s for s in steps if isinstance(s, dict) and s.get("id") not in nodes_to_remove]
        spec["edges"] = _sorted_edges(new_edges)
    return warnings


def _enforce_fail_branch_budget(spec: dict, max_fail_branch_nodes: int = 0) -> list[str]:
    warnings: list[str] = []
    steps = spec.get("steps", [])
    edges = spec.get("edges", [])
    if not isinstance(steps, list) or not isinstance(edges, list):
        return warnings
    if max_fail_branch_nodes < 0:
        max_fail_branch_nodes = 0

    candidates: list[tuple[int, int, str]] = []
    ordered_ids: list[str] = []
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        sid = step.get("id")
        if not sid:
            continue
        stype = step.get("type")
        if stype not in {"tool", "code"}:
            continue
        cfg = step.get("config", {}) if isinstance(step.get("config"), dict) else {}
        if cfg.get("error_strategy") == "fail-branch":
            sid_str = str(sid)
            ordered_ids.append(sid_str)
            name = sid_str.lower()
            priority = 0
            if any(k in name for k in ["ftp", "download", "db", "database", "write", "upload", "http", "request"]):
                priority += 3
            if any(k in name for k in ["clean", "enrich", "geo", "risk"]):
                priority += 1
            candidates.append((priority, idx, sid_str))

    if len(candidates) <= max_fail_branch_nodes:
        return warnings

    keep = set()
    for priority, idx, sid in sorted(candidates, key=lambda x: (-x[0], x[1]))[:max_fail_branch_nodes]:
        keep.add(sid)
    to_drop = set(ordered_ids) - keep
    for step in steps:
        if not isinstance(step, dict):
            continue
        sid = str(step.get("id") or "")
        if not sid or sid not in to_drop:
            continue
        cfg = step.get("config", {}) if isinstance(step.get("config"), dict) else {}
        if cfg.get("error_strategy") == "fail-branch":
            cfg.pop("error_strategy", None)
            step["config"] = cfg

    spec["edges"] = _sorted_edges([
        e for e in edges
        if not (
            isinstance(e, dict)
            and str(e.get("source") or "") in to_drop
            and str(e.get("source_handle") or "") in {"success-branch", "fail-branch"}
        )
    ])
    warnings.append(f"已限制 fail-branch 节点数量为 {max_fail_branch_nodes}，并移除多余 fail-branch 配置")
    return warnings


def _prune_orphan_fallback_nodes(spec: dict) -> list[str]:
    warnings: list[str] = []
    steps = spec.get("steps", [])
    edges = spec.get("edges", [])
    if not isinstance(steps, list) or not isinstance(edges, list):
        return warnings

    incoming: dict[str, int] = {}
    outgoing: dict[str, int] = {}
    for e in edges:
        if not isinstance(e, dict):
            continue
        src = e.get("source")
        tgt = e.get("target")
        if src:
            outgoing[str(src)] = outgoing.get(str(src), 0) + 1
        if tgt:
            incoming[str(tgt)] = incoming.get(str(tgt), 0) + 1

    remove_ids: set[str] = set()
    for step in steps:
        if not isinstance(step, dict):
            continue
        sid = str(step.get("id") or "")
        if not sid:
            continue
        stype = step.get("type")
        title = str(step.get("title") or "")
        prompt = str(step.get("prompt") or "")
        is_fallback_llm = (stype == "llm") and (sid.startswith("llm_fallback") or title == "失败兜底" or prompt.startswith("上游执行失败"))
        is_fallback_agg = (stype == "variable_aggregator") and (sid.startswith("agg_") or title == "结果汇合")
        if not (is_fallback_llm or is_fallback_agg):
            continue
        inc = incoming.get(sid, 0)
        out = outgoing.get(sid, 0)
        if inc == 0 or out == 0:
            remove_ids.add(sid)

    if not remove_ids:
        return warnings

    spec["steps"] = [s for s in steps if isinstance(s, dict) and str(s.get("id") or "") not in remove_ids]
    spec["edges"] = _sorted_edges([
        e for e in edges
        if isinstance(e, dict) and str(e.get("source") or "") not in remove_ids and str(e.get("target") or "") not in remove_ids
    ])
    warnings.append(f"已清理孤立兜底节点: {sorted(remove_ids)}")
    return warnings


def _wrap_exec_node_with_fail_branch(spec: dict, allow_autowrap: bool = False) -> list[str]:
    warnings: list[str] = []
    steps = spec.get("steps", [])
    edges = spec.get("edges", [])
    if not isinstance(steps, list) or not isinstance(edges, list):
        return warnings

    step_by_id = {s.get("id"): s for s in steps if isinstance(s, dict) and s.get("id")}
    step_type_map = {sid: step_by_id[sid].get("type") for sid in step_by_id}

    outgoing: dict[str, list[dict]] = {}
    for e in edges:
        if not isinstance(e, dict):
            continue
        src = e.get("source")
        if not src:
            continue
        outgoing.setdefault(src, []).append(e)

    new_edges = [e for e in edges if isinstance(e, dict)]

    for step in list(steps):
        if not isinstance(step, dict):
            continue
        stype = step.get("type")
        if stype not in {"tool", "code"}:
            continue
        sid = step.get("id")
        if not sid:
            continue
        cfg = step.get("config", {}) if isinstance(step.get("config"), dict) else {}
        error_strategy = cfg.get("error_strategy")
        if error_strategy != "fail-branch":
            continue
        outs = outgoing.get(sid, [])
        if not outs:
            cfg.pop("error_strategy", None)
            step["config"] = cfg
            continue
        handles = {str(e.get("source_handle") or e.get("branch") or "source") for e in outs if isinstance(e, dict)}
        has_any_branch_handle = ("success-branch" in handles) or ("fail-branch" in handles)
        if not allow_autowrap and not has_any_branch_handle:
            cfg.pop("error_strategy", None)
            step["config"] = cfg
            for e in outs:
                if not isinstance(e, dict):
                    continue
                if str(e.get("source_handle") or "") in {"success-branch", "fail-branch"}:
                    e.pop("source_handle", None)
            warnings.append(f"已移除 {sid} 的 fail-branch 配置以避免生成冗余兜底节点")
            continue
        if not allow_autowrap:
            continue
        if has_any_branch_handle:
            continue
        target_ids = [e.get("target") for e in outs if e.get("target")]
        if not target_ids:
            continue
        primary_target = None
        for tid in target_ids:
            if step_type_map.get(tid) in {"llm", "template", "answer"}:
                primary_target = tid
                break
        if not primary_target:
            primary_target = target_ids[0]

        fallback_llm_id = _new_id("llm_fallback")
        agg_id = _new_id("agg")
        if len(steps) + 2 > MAX_NODE_LIMIT:
            if error_strategy == "fail-branch":
                cfg.pop("error_strategy", None)
                step["config"] = cfg
            warnings.append(f"节点数接近上限，跳过为 {sid} 插入 fail-branch 兜底链路")
            continue

        steps.append({
            "id": fallback_llm_id,
            "type": "llm",
            "title": "失败兜底",
            "prompt": "上游执行失败。请根据用户输入与已知上下文，给出可交付的替代结果，并说明关键假设。",
        })
        steps.append({
            "id": agg_id,
            "type": "variable_aggregator",
            "title": "结果汇合",
            "config": {},
        })

        cfg["error_strategy"] = "fail-branch"
        step["config"] = cfg

        new_edges = [e for e in new_edges if not (e.get("source") == sid and e.get("target") == primary_target)]
        new_edges.append({"source": sid, "target": agg_id, "source_handle": "success-branch"})
        new_edges.append({"source": sid, "target": fallback_llm_id, "source_handle": "fail-branch"})
        new_edges.append({"source": fallback_llm_id, "target": agg_id})
        new_edges.append({"source": agg_id, "target": primary_target})

        # Remove any other unhandled edges from sid, and route them from agg_id instead
        other_unhandled_outs = [e for e in new_edges if e.get("source") == sid and not e.get("source_handle")]
        new_edges = [e for e in new_edges if e not in other_unhandled_outs]
        for oe in other_unhandled_outs:
            new_edges.append({"source": agg_id, "target": oe.get("target")})

        warnings.append(f"为 {sid} 启用 fail-branch 并插入兜底链路（{fallback_llm_id}->{agg_id}->{primary_target}）")

    spec["steps"] = steps
    spec["edges"] = _sorted_edges(new_edges)
    return warnings


def _prune_redundant_nodes(spec: dict) -> list[str]:
    warnings: list[str] = []
    steps = spec.get("steps", [])
    edges = spec.get("edges", [])
    if not isinstance(steps, list) or not isinstance(edges, list):
        return warnings

    step_by_id = {s.get("id"): s for s in steps if isinstance(s, dict) and s.get("id")}
    incoming: dict[str, list[dict]] = {}
    outgoing: dict[str, list[dict]] = {}

    for e in edges:
        if not isinstance(e, dict):
            continue
        incoming.setdefault(e.get("target"), []).append(e)
        outgoing.setdefault(e.get("source"), []).append(e)

    nodes_to_remove = set()
    for step in steps:
        if not isinstance(step, dict):
            continue
        sid = step.get("id")
        if not sid or step.get("type") != "llm":
            continue

        prompt = step.get("prompt", "").strip()
        # If it's a simple passthrough node
        if len(prompt) < 15 and ("透传" in prompt or "直接输出" in prompt or prompt == "请根据用户输入完成任务。"):
            inc = incoming.get(sid, [])
            out = outgoing.get(sid, [])
            if len(inc) == 1 and len(out) == 1:
                # We can safely prune this node
                nodes_to_remove.add(sid)

    if not nodes_to_remove:
        return warnings

    new_steps = [s for s in steps if s.get("id") not in nodes_to_remove]
    new_edges = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        if e.get("source") in nodes_to_remove or e.get("target") in nodes_to_remove:
            continue
        new_edges.append(e)

    for sid in nodes_to_remove:
        inc = incoming.get(sid)[0]
        out = outgoing.get(sid)[0]
        new_edge = {
            "source": inc.get("source"),
            "target": out.get("target")
        }
        if inc.get("branch"):
            new_edge["branch"] = inc.get("branch")
        if inc.get("source_handle"):
            new_edge["source_handle"] = inc.get("source_handle")
        new_edges.append(new_edge)
        warnings.append(f"已修剪冗余透传节点: {sid}")

    spec["steps"] = new_steps
    spec["edges"] = _sorted_edges(new_edges)
    return warnings


def normalize_workflow_spec_v2(spec: dict, requirement: dict | None = None) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    normalized = copy.deepcopy(spec if isinstance(spec, dict) else {})
    if not isinstance(normalized.get("steps"), list):
        normalized["steps"] = []
    if not isinstance(normalized.get("edges"), list):
        normalized["edges"] = []

    runtime_cfg = {}
    if isinstance(requirement, dict) and isinstance(requirement.get("runtime_config"), dict):
        runtime_cfg = requirement.get("runtime_config", {})
    allow_autofix_ifelse = bool(runtime_cfg.get("allow_autofix_ifelse", DEFAULT_ALLOW_AUTOFIX_IFELSE))
    allow_autowrap_fail_branch = bool(runtime_cfg.get("allow_autowrap_fail_branch", DEFAULT_ALLOW_AUTOWRAP_FAIL_BRANCH))
    max_fail_branch_nodes = int(runtime_cfg.get("max_fail_branch_nodes", DEFAULT_MAX_FAIL_BRANCH_NODES) or 0)

    warnings.extend(_prune_fail_branch_wrappers(normalized))
    warnings.extend(_enforce_fail_branch_budget(normalized, max_fail_branch_nodes=max_fail_branch_nodes))
    warnings.extend(_prune_orphan_fallback_nodes(normalized))
    warnings.extend(_prune_redundant_nodes(normalized))
    warnings.extend(_normalize_edge_semantics(normalized))
    warnings.extend(_prune_invalid_ifelse_outgoing_edges(normalized))
    warnings.extend(_ensure_ifelse_branch_edges(normalized, allow_autofix=allow_autofix_ifelse))
    warnings.extend(_wrap_exec_node_with_fail_branch(normalized, allow_autowrap=allow_autowrap_fail_branch))
    warnings.extend(_insert_variable_aggregators_for_conditional_merges(normalized))
    normalized["edges"] = _sorted_edges(normalized.get("edges", []))
    normalized.setdefault("meta", {})
    normalized["meta"]["allow_autofix_ifelse"] = allow_autofix_ifelse
    normalized["meta"]["allow_autowrap_fail_branch"] = allow_autowrap_fail_branch
    normalized["meta"]["max_fail_branch_nodes"] = max_fail_branch_nodes
    autofix_warnings = [w for w in warnings if "已" in w]
    normalized["meta"]["autofix_warnings"] = len(autofix_warnings)
    if autofix_warnings:
        RUNTIME_METRICS["spec_autofix_total"] += len(autofix_warnings)
        RUNTIME_METRICS["spec_autofix_ifelse_edges"] += len([w for w in autofix_warnings if "ifelse" in w and "补" in w])
        RUNTIME_METRICS["spec_autofix_fail_branch_wraps"] += len([w for w in autofix_warnings if "fail-branch" in w])
        RUNTIME_METRICS["spec_autofix_aggregators"] += len([w for w in autofix_warnings if "variable_aggregator" in w])
    return normalized, warnings
