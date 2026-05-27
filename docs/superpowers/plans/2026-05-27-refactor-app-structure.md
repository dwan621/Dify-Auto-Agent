# Refactor app.py into Clean Modules — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split the 4650-line monolithic `app.py` into 7 focused modules + 1 slim entry point, remove ~500 lines of dead legacy code, isolate still-used legacy functions in `legacy.py`.

**Architecture:** Bottom-up extraction — shared utilities first, then leaf modules (llm_client, validation, normalization), then orchestration modules (analysis, yaml_compiler), then legacy isolation + route extraction, finally slimming app.py. Every step leaves a working app with all tests passing.

**Tech Stack:** Python 3.12, Flask 3.x, pytest 8.x

---

## File Structure

| File | Action | Lines | Responsibility |
|------|--------|-------|----------------|
| `utils.py` | Create | ~120 | Shared constants, JSON helpers, URL safety, metrics, logging |
| `llm_client.py` | Create | ~190 | LLM provider management, model runtime |
| `spec_validation.py` | Create | ~250 | `validate_workflow_spec_v2` + helpers |
| `spec_normalization.py` | Create | ~600 | 9 normalization passes |
| `spec_analysis.py` | Create | ~450 | Requirement → candidate specs pipeline |
| `legacy.py` | Create | ~700 | Still-used legacy functions, isolated for later migration |
| `yaml_compiler.py` | Create | ~950 | `compile_workflow_spec_to_dify_yaml` + all helpers |
| `routes.py` | Create | ~300 | All 11 Flask route handlers |
| `app.py` | Modify | ~50 → final | Config, Flask app creation, `__main__` |

Dead code deleted: `llm_analyze_requirement`, `build_branching_config`, `enrich_spec_to_multistage`, `infer_scene_from_spec`, `legacy_classify_intent`, `build_followup_text`, `build_followup_text_from_questions`, `build_preview`, `build_system_prompt`, `generate_yaml_from_template`, `generate_yaml_content`, `generate_yaml_with_ai`, `load_template_example`, `llm_generate_yaml`, `validate_generated_yaml`, `llm_repair_yaml`, `compile_workflow_spec_to_yaml`.

---

### Task 1: Create `utils.py` — shared constants, helpers, metrics

**Files:**
- Create: `utils.py`
- Modify: `app.py` (remove extracted code, add import)

- [ ] **Step 1: Write `utils.py`**

Move these items from `app.py` to `utils.py`:

**Constants** (from lines 200-211):
```python
import os
import re
import json
import time
import uuid
from datetime import datetime
from typing import Any
import json_repair

MAX_NODE_LIMIT = 24
PLANNING_MODE = "llm_v2"
PROMPT_VERSION = "v2.1"
SCHEMA_VERSION = "wf-spec.v2"
DEFAULT_ALLOW_AUTOFIX_IFELSE = False
DEFAULT_ALLOW_AUTOWRAP_FAIL_BRANCH = False
DEFAULT_MAX_FAIL_BRANCH_NODES = 2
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
```

**JSON helpers** (from lines 394-427):
```python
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
            raise ValueError("无法从 LLM 输出中解析 JSON")
        return json_repair.loads(match.group())


def _safe_json_load_dict(content: str) -> dict:
    result = _safe_json_load(content)
    if isinstance(result, dict):
        return result
    if isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict):
        return result[0]
    raise ValueError(f"Expected dict, got {type(result).__name__}")
```

**URL/header safety** (from lines 610-636):
```python
from urllib.parse import urlparse


def _tool_url_is_safe(url: str) -> bool:
    if not url or not isinstance(url, str):
        return False
    host = urlparse(url).hostname
    if not host:
        return False
    return host in SAFE_TOOL_HOSTS


def _tool_headers_are_safe(headers: Any) -> bool:
    if headers is None:
        return True
    if isinstance(headers, dict):
        return all(isinstance(k, str) and isinstance(v, str) for k, v in headers.items())
    if isinstance(headers, list):
        return all(
            isinstance(item, dict) and isinstance(item.get("key"), str) and isinstance(item.get("value"), str)
            for item in headers
        )
    return False
```

**Metrics and logging** (from lines 1684-1721):
```python
import statistics

RUNTIME_METRICS = {
    "analyze_total": 0,
    "analyze_success": 0,
    "analyze_fail": 0,
    "analyze_latency_ms": [],
    "generate_total": 0,
    "generate_success": 0,
    "generate_fail": 0,
    "generate_latency_ms": [],
    "compile_success": 0,
    "compile_fail": 0,
    "compile_latency_ms": [],
    "dify_import_success": 0,
    "dify_import_fail": 0,
    "import_latency_ms": [],
}

ARTIFACT_DIR: str = ""  # set by app.py during startup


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
    RUNTIME_METRICS["analyze_latency_ms"].append(latency_ms)
    if success:
        RUNTIME_METRICS["analyze_success"] += 1
    else:
        RUNTIME_METRICS["analyze_fail"] += 1


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(statistics.quantiles(sorted(values), n=20)[18])


def log_event(event: str, trace_id: str, **kwargs):
    payload = {
        "event": event,
        "trace_id": trace_id,
        "timestamp": datetime.now().isoformat(),
        **kwargs,
    }
    print(json.dumps(payload, ensure_ascii=False))
```

- [ ] **Step 2: Remove extracted code from `app.py` and add import**

Remove lines 200-207 (`MAX_NODE_LIMIT` through `SAFE_TOOL_HOSTS`), lines 212-231 (`CODE_TEMPLATE_LIBRARY`), lines 236-250+ (`RUNTIME_METRICS`), lines 394-427 (`_strip_json_code_fence` through `_safe_json_load_dict`), lines 610-636 (`_tool_url_is_safe` and `_tool_headers_are_safe`), lines 1684-1721 (`_save_artifact`, `_record_analyze_metrics`, `_p95`, `log_event`).

Add at top of `app.py` after existing imports:
```python
from utils import (
    MAX_NODE_LIMIT, PLANNING_MODE, PROMPT_VERSION, SCHEMA_VERSION,
    DEFAULT_ALLOW_AUTOFIX_IFELSE, DEFAULT_ALLOW_AUTOWRAP_FAIL_BRANCH,
    DEFAULT_MAX_FAIL_BRANCH_NODES, SAFE_TOOL_HOSTS, CODE_TEMPLATE_LIBRARY,
    RUNTIME_METRICS, ARTIFACT_DIR,
    _strip_json_code_fence, _safe_json_load, _safe_json_load_dict,
    _tool_url_is_safe, _tool_headers_are_safe,
    _new_id, _save_artifact, _record_analyze_metrics, _p95, log_event,
)
```

Also add the `ARTIFACT_DIR` assignment after `GENERATED_DIR` in app.py:
```python
ARTIFACT_DIR = os.path.join(GENERATED_DIR, "artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)
```
(Remove the now-duplicate `ARTIFACT_DIR` definition from the old location and the standalone `os.makedirs(ARTIFACT_DIR, exist_ok=True)` at old line 234.)

Remove the `from urllib.parse import urlparse` import (line 8) if no longer needed in app.py after extraction (it's now in utils.py).

- [ ] **Step 3: Run tests to verify no breakage**

Run: `pytest tests/ -v`
Expected: all tests PASS.

- [ ] **Step 4: Commit**

```bash
git add utils.py app.py
git commit -m "refactor: extract utils.py with shared constants, helpers, metrics"
```

---

### Task 2: Create `llm_client.py` — LLM client management

**Files:**
- Create: `llm_client.py`
- Modify: `app.py` (remove extracted code, add import)

- [ ] **Step 1: Write `llm_client.py`**

Move from `app.py` lines 35-37, 40-192:

```python
import os
import time
from dotenv import load_dotenv
from openai import OpenAI
import httpx

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
FALLBACK_API_KEY = os.getenv("FALLBACK_API_KEY", "")
FALLBACK_BASE_URL = os.getenv("FALLBACK_BASE_URL", "")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "")

BROKEN_LOCAL_PROXY = "http://127.0.0.1:9"
PROXY_ENV_KEYS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")
MODEL_CHECK_INTERVAL_SECONDS = 30

MODEL_RUNTIME: dict = {}


def _has_broken_local_proxy() -> bool:
    for k in PROXY_ENV_KEYS:
        v = os.environ.get(k, "")
        if v and BROKEN_LOCAL_PROXY in v:
            return True
    return False


def _build_openai_client(api_key: str, base_url: str) -> OpenAI | None:
    if not api_key or not base_url:
        return None
    timeout = httpx.Timeout(30.0, connect=10.0)
    client_kwargs = {"api_key": api_key, "base_url": base_url, "timeout": timeout}
    if _has_broken_local_proxy():
        client_kwargs["http_client"] = httpx.Client(proxy="")
    return OpenAI(**client_kwargs)


def _build_model_clients() -> dict[str, dict]:
    providers = {}
    if DEEPSEEK_API_KEY:
        providers["deepseek"] = {
            "client": _build_openai_client(DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL),
            "model": DEEPSEEK_MODEL,
            "priority": 1,
        }
    if FALLBACK_API_KEY and FALLBACK_BASE_URL:
        providers["fallback"] = {
            "client": _build_openai_client(FALLBACK_API_KEY, FALLBACK_BASE_URL),
            "model": FALLBACK_MODEL,
            "priority": 2,
        }
    return providers


def _ping_model_client(client: OpenAI, model: str) -> tuple[bool, str]:
    # [full function body from app.py lines 95-107]
    ...

# Continue with: _refresh_model_runtime, _get_active_model_client,
# _model_required_error_payload, model_ready, call_llm_chat,
# test_deepseek_connection, get_proxy_env_snapshot, get_asset_version
# (exact full code from app.py lines 109-191)
```

Use the full function bodies from `app.py` lines 95-191 verbatim — do not modify any logic.

- [ ] **Step 2: Remove extracted code from `app.py` and import**

Delete lines 25-37 (env vars and proxy constants), lines 40-192 (LLM client functions through `call_llm_chat`), lines 365-391 (`test_deepseek_connection`, `get_proxy_env_snapshot`, `get_asset_version`).

Delete the stale `_refresh_model_runtime(force=True)` call (old line 193) and `deepseek_client = ...` assignment (old line 194) — these are now in `llm_client.py`.

At top of `app.py`, add:
```python
from llm_client import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    FALLBACK_API_KEY, FALLBACK_BASE_URL, FALLBACK_MODEL,
    MODEL_RUNTIME, MODEL_CHECK_INTERVAL_SECONDS,
    _refresh_model_runtime, _get_active_model_client,
    _model_required_error_payload, model_ready, call_llm_chat,
    test_deepseek_connection, get_proxy_env_snapshot, get_asset_version,
    _has_broken_local_proxy,
)
```

- [ ] **Step 3: Run tests**

Run: `pytest tests/ -v`
Expected: all tests PASS.

- [ ] **Step 4: Commit**

```bash
git add llm_client.py app.py
git commit -m "refactor: extract llm_client.py with LLM provider management"
```

---

### Task 3: Create `spec_validation.py` — workflow spec validation

**Files:**
- Create: `spec_validation.py`
- Modify: `app.py` (remove extracted code, add import)

- [ ] **Step 1: Write `spec_validation.py`**

Move from `app.py` lines 640-855:

```python
"""Workflow spec validation (v2)."""
from utils import MAX_NODE_LIMIT, _tool_url_is_safe, _tool_headers_are_safe


def _has_path(start_ids: list[str], answer_ids: list[str], edges: list[dict]) -> bool:
    # [exact body from app.py lines 640-658]
    ...


def _has_cycle(step_ids: set[str], edges: list[dict]) -> bool:
    # [exact body from app.py lines 660-680]
    ...


def validate_workflow_spec_v2(spec: dict, max_nodes: int = MAX_NODE_LIMIT) -> dict:
    # [exact body from app.py lines 682-855]
    ...
```

Copy all three function bodies verbatim from `app.py`.

- [ ] **Step 2: Remove extracted code from `app.py` and add import**

Delete lines 640-855 from `app.py`.

Add import:
```python
from spec_validation import validate_workflow_spec_v2
```

- [ ] **Step 3: Run tests**

Run: `pytest tests/ -v`
Expected: all tests PASS.

- [ ] **Step 4: Commit**

```bash
git add spec_validation.py app.py
git commit -m "refactor: extract spec_validation.py with v2 validation logic"
```

---

### Task 4: Create `spec_normalization.py` — normalization passes

**Files:**
- Create: `spec_normalization.py`
- Modify: `app.py` (remove extracted code, add import)

- [ ] **Step 1: Write `spec_normalization.py`**

Move from `app.py` lines 857-1601:

```python
"""Workflow spec normalization passes (v2)."""
import copy
from utils import (
    MAX_NODE_LIMIT, _new_id,
    DEFAULT_ALLOW_AUTOFIX_IFELSE, DEFAULT_ALLOW_AUTOWRAP_FAIL_BRANCH,
    DEFAULT_MAX_FAIL_BRANCH_NODES,
)


def deterministic_fix_workflow_spec_v2(spec: dict) -> tuple[dict, list[str]]:
    # [exact body from app.py lines 857-959]
    ...


def _sorted_edges(edges: list[dict]) -> list[dict]:
    # [exact body from app.py lines 961-971]
    ...


def _pick_default_target_id(spec: dict) -> str | None:
    # [exact body from app.py lines 973-983]
    ...


def _normalize_edge_semantics(spec: dict) -> list[str]:
    # [exact body from app.py lines 985-1018]
    ...


def _ensure_ifelse_branch_edges(spec: dict, allow_autofix: bool = False) -> list[str]:
    # [exact body from app.py lines 1020-1065]
    ...


def _prune_invalid_ifelse_outgoing_edges(spec: dict) -> list[str]:
    # [exact body from app.py lines 1067-1113]
    ...


def _insert_variable_aggregators_for_conditional_merges(spec: dict) -> list[str]:
    # [exact body from app.py lines 1115-1178]
    ...


def _prune_fail_branch_wrappers(spec: dict) -> list[str]:
    # [exact body from app.py lines 1180-1276]
    ...


def _enforce_fail_branch_budget(spec: dict, max_fail_branch_nodes: int = 0) -> list[str]:
    # [exact body from app.py lines 1278-1338]
    ...


def _prune_orphan_fallback_nodes(spec: dict) -> list[str]:
    # [exact body from app.py lines 1340-1388]
    ...


def _wrap_exec_node_with_fail_branch(spec: dict, allow_autowrap: bool = False) -> list[str]:
    # [exact body from app.py lines 1390-1498]
    ...


def _prune_redundant_nodes(spec: dict) -> list[str]:
    # [exact body from app.py lines 1500-1562]
    ...


def normalize_workflow_spec_v2(spec: dict, requirement: dict | None = None) -> tuple[dict, list[str]]:
    # [exact body from app.py lines 1564-1601]
    ...
```

Copy all function bodies verbatim — no logic changes.

- [ ] **Step 2: Remove extracted code from `app.py` and add import**

Delete lines 857-1601 from `app.py`.

Add import:
```python
from spec_normalization import (
    deterministic_fix_workflow_spec_v2,
    normalize_workflow_spec_v2,
)
```

- [ ] **Step 3: Run tests**

Run: `pytest tests/ -v`
Expected: all tests PASS.

- [ ] **Step 4: Commit**

```bash
git add spec_normalization.py app.py
git commit -m "refactor: extract spec_normalization.py with 9 normalization passes"
```

---

### Task 5: Create `spec_analysis.py` — analysis pipeline

**Files:**
- Create: `spec_analysis.py`
- Modify: `app.py` (remove extracted code, add import)

- [ ] **Step 1: Write `spec_analysis.py`**

Move from `app.py` lines 429-608 and 1603-1836:

```python
"""Requirement analysis and candidate planning pipeline (v2)."""
import copy
import time
from utils import (
    PLANNING_MODE, PROMPT_VERSION, SCHEMA_VERSION,
    _strip_json_code_fence, _safe_json_load, _safe_json_load_dict,
    _save_artifact, _record_analyze_metrics, log_event,
    DEFAULT_ALLOW_AUTOFIX_IFELSE, DEFAULT_ALLOW_AUTOWRAP_FAIL_BRANCH,
    DEFAULT_MAX_FAIL_BRANCH_NODES,
)
from llm_client import (
    MODEL_RUNTIME, _refresh_model_runtime,
    call_llm_chat,
)
from spec_validation import validate_workflow_spec_v2
from spec_normalization import (
    deterministic_fix_workflow_spec_v2,
    normalize_workflow_spec_v2,
)


def _coerce_scene(scene: str) -> str:
    # [exact body from app.py lines 429-436]
    ...


def _normalize_requirement_v2(requirement: dict, user_input: str) -> dict:
    # [exact body from app.py lines 438-488]
    ...


def _estimate_complexity_level(user_input: str, requirement: dict) -> str:
    # [exact body from app.py lines 490-508]
    ...


def _candidate_count_for_level(level: str) -> int:
    # [exact body from app.py lines 510-512]
    ...


def llm_structure_requirement_v2(user_input: str) -> dict:
    # [exact body from app.py lines 514-546]
    ...


def llm_plan_workflow_candidate_v2(requirement: dict, temperature: float = 0.25) -> dict:
    # [exact body from app.py lines 548-608]
    ...


def llm_repair_workflow_spec_v2(spec: dict, errors: list[str], requirement: dict) -> dict:
    # [exact body from app.py lines 1603-1620]
    ...


def _score_candidate_v2(spec: dict, requirement: dict, validation: dict) -> float:
    # [exact body from app.py lines 1622-1671]
    ...


def _build_candidate_brief(candidate_id: str, score: float, validation: dict) -> dict:
    # [exact body from app.py lines 1673-1682]
    ...


def analyze_with_llm_v2(user_input: str) -> dict:
    # [exact body from app.py lines 1723-1836]
    ...
```

Copy all function bodies verbatim.

- [ ] **Step 2: Remove extracted code from `app.py` and add import**

Delete lines 429-608 and lines 1603-1836 from `app.py`.

Add import:
```python
from spec_analysis import (
    analyze_with_llm_v2,
    _normalize_requirement_v2, _estimate_complexity_level,
    llm_structure_requirement_v2, _coerce_scene,
)
```

- [ ] **Step 3: Run tests**

Run: `pytest tests/ -v`
Expected: all tests PASS.

- [ ] **Step 4: Commit**

```bash
git add spec_analysis.py app.py
git commit -m "refactor: extract spec_analysis.py with analysis pipeline"
```

---

### Task 6: Create `legacy.py` — isolate still-used legacy code, delete dead code

**Files:**
- Create: `legacy.py`
- Modify: `app.py` (remove legacy + dead code, add import for still-used functions)

- [ ] **Step 1: Write `legacy.py` with only still-used functions**

```python
"""Legacy functions still wired into active routes.
Isolated for later migration to v2 equivalents.
"""
import copy
import re
from utils import (
    MAX_NODE_LIMIT, SAFE_TOOL_HOSTS, CODE_TEMPLATE_LIBRARY,
    _new_id, _strip_json_code_fence, _safe_json_load, _safe_json_load_dict,
)
from spec_validation import validate_workflow_spec_v2


def _extract_selection_features(requirement: dict) -> dict[str, bool]:
    # [exact body from app.py lines 2175-2190]
    ...


def choose_execution_nodes(requirement, spec, complexity_level="normal"):
    # [exact body from app.py lines 2192-2255]
    ...


def normalize_output_contract(scene: str, output_contract: dict | None) -> dict:
    # [exact body from app.py lines 2560-2607]
    ...


def build_formatting_prompt(scene: str, output_contract: dict) -> str:
    # [exact body from app.py lines 2609-2623]
    ...


def build_output_template(scene: str, output_contract: dict) -> str:
    # [exact body from app.py lines 2625-2640]
    ...


def build_preview_from_spec(spec: dict) -> dict:
    # [exact body from app.py lines 2746-2771]
    ...


def _dedup_edges(edges: list[dict]) -> list[dict]:
    # [exact body from app.py lines 2773-2785]
    ...


def _prune_exec_nodes(spec: dict, max_exec_nodes: int | None, budget_level: str | None) -> dict:
    # [exact body from app.py lines 2787-2839]
    ...


def synthesize_workflow_spec(requirement: dict) -> dict:
    # [exact body from app.py lines 2257-2558]
    ...


def apply_user_config_to_spec(spec: dict, data: dict) -> dict:
    # [exact body from app.py lines 2841-2914]
    ...


def validate_workflow_spec(spec: dict):
    # [exact body from app.py lines 2916-2923]
    ...


def schema_self_check() -> bool:
    # [exact body from app.py lines 2925-2940]
    ...
```

- [ ] **Step 2: Delete dead code from `app.py`**

Delete lines 1839-2003 (`llm_analyze_requirement`), lines 2005-2173 (`build_branching_config`), lines 2642-2744 (`enrich_spec_to_multistage`, `infer_scene_from_spec`), lines 2947-3233 (`compile_workflow_spec_to_yaml`, `load_template_example`, `llm_generate_yaml`, `validate_generated_yaml`, `llm_repair_yaml`, `legacy_classify_intent`, `build_followup_text`, `build_followup_text_from_questions`, `build_preview`, `build_system_prompt`, `generate_yaml_from_template`), lines 3489-3540 (`generate_yaml_content`, `generate_yaml_with_ai`).

Delete the remaining `_coerce_scene` and remaining already-extracted functions that still exist in app.py.

Delete redundant imports (`json_repair` — now only in utils.py).

- [ ] **Step 3: Remove still-used legacy code from `app.py` and add import**

Delete lines 2175-2940 (still-used legacy functions that are now in `legacy.py`).

Add import:
```python
from legacy import (
    apply_user_config_to_spec, validate_workflow_spec,
    build_preview_from_spec, schema_self_check,
    build_formatting_prompt, build_output_template, normalize_output_contract,
)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/ -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add legacy.py app.py
git commit -m "refactor: extract legacy.py, remove dead code"
```

---

### Task 7: Create `yaml_compiler.py` — Dify YAML compilation

**Files:**
- Create: `yaml_compiler.py`
- Modify: `app.py` (remove extracted code, add import)

- [ ] **Step 1: Write `yaml_compiler.py`**

Move from `app.py` lines 2943-2945, 3542-4528:

```python
"""Dify DSL YAML compilation from workflow spec."""
import os
import re
import yaml
import copy
import uuid
from utils import CODE_TEMPLATE_LIBRARY, _new_id
from legacy import build_formatting_prompt, build_output_template, normalize_output_contract

# These imports needed for Dify API calls:
import requests

DIFY_API_URL = ""  # set by app.py during startup
DIFY_API_KEY = ""
DIFY_CONSOLE_URL = ""


def _get_step_type_map(steps: list) -> dict:
    # [exact body from app.py lines 2943-2945]
    ...


def load_dify_seed_template() -> dict:
    # [exact body from app.py lines 3546-3553] — uses YAML_TEMPLATE_DIR
    ...


def load_dify_named_seed(filename: str) -> dict:
    # [exact body from app.py lines 3555-3562] — uses YAML_TEMPLATE_DIR
    ...


# ... all remaining helper functions through line 4528 ...
# Include: _find_seed_node, _find_seed_edge, _build_start_variables,
# _find_latest_text_source, _find_latest_text_sources,
# _spec_ref_to_value_selector, _convert_spec_placeholders_to_dify,
# _resolve_prompt_input_var, _build_llm_prompt,
# _find_previous_step_id, _find_previous_step_ids,
# _find_answer_source_id, _resolve_output_var,
# _headers_to_dify_string, _resolve_tool_config, _resolve_code_config,
# _build_step_branch_map, _normalize_branch_y_map,
# compile_workflow_spec_to_dify_yaml, validate_compiled_dify_yaml,
# _resolve_source_handle, _resolve_target_handle, _to_dify_node_type,
# _import_yaml_to_dify
```

**Important:** `load_dify_seed_template()` and `load_dify_named_seed()` use `YAML_TEMPLATE_DIR`. This must be importable. Add at top of `yaml_compiler.py`:

```python
YAML_TEMPLATE_DIR = ""  # set by app.py during startup
```

And in `app.py`, after all imports and before routes:
```python
import yaml_compiler as yc
yc.YAML_TEMPLATE_DIR = YAML_TEMPLATE_DIR
yc.DIFY_API_URL = DIFY_API_URL
yc.DIFY_API_KEY = DIFY_API_KEY
yc.DIFY_CONSOLE_URL = DIFY_CONSOLE_URL
```

Alternatively, pass these as module-level values. Since app.py sets them during import time, this works.

- [ ] **Step 2: Remove extracted code from `app.py` and add import**

Delete lines 2943-2945 and lines 3542-4528 from `app.py`.

Add import:
```python
from yaml_compiler import (
    compile_workflow_spec_to_dify_yaml,
    validate_compiled_dify_yaml,
    _import_yaml_to_dify,
)
```

Add the module config lines after imports.

- [ ] **Step 3: Run tests**

Run: `pytest tests/ -v`
Expected: all tests PASS.

- [ ] **Step 4: Commit**

```bash
git add yaml_compiler.py app.py
git commit -m "refactor: extract yaml_compiler.py with Dify YAML compilation"
```

---

### Task 8: Create `routes.py` — all Flask route handlers

**Files:**
- Create: `routes.py`
- Modify: `app.py` (remove routes, keep only app creation + config)

- [ ] **Step 1: Write `routes.py`**

Move from `app.py` lines 2979-2983 and 3237-4645:

```python
"""Flask route handlers."""
import os
import copy
import time
import uuid
import yaml
from flask import render_template, request, jsonify, send_from_directory, Response
from datetime import datetime

from llm_client import (
    MODEL_RUNTIME, _refresh_model_runtime,
    model_ready, _model_required_error_payload,
    test_deepseek_connection, get_proxy_env_snapshot, _has_broken_local_proxy,
    get_asset_version,
)
from utils import (
    MAX_NODE_LIMIT, PLANNING_MODE, PROMPT_VERSION, SCHEMA_VERSION,
    RUNTIME_METRICS, CODE_TEMPLATE_LIBRARY, ARTIFACT_DIR,
    _record_analyze_metrics, log_event, _save_artifact,
)
from spec_analysis import analyze_with_llm_v2
from spec_validation import validate_workflow_spec_v2
from spec_normalization import normalize_workflow_spec_v2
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

# These are set by app.py after import:
GENERATED_DIR = ""
YAML_TEMPLATE_DIR = ""
DIFY_API_URL = ""
DIFY_CONSOLE_URL = ""


def register_routes(app):
    """Register all routes on the Flask app."""

    @app.route("/")
    def index():
        return render_template("index.html", asset_version=get_asset_version())

    @app.route("/favicon.ico")
    def favicon():
        # [exact body from app.py lines 3242-3247]
        ...

    @app.route("/health", methods=["GET"])
    def health():
        # [exact body from app.py lines 3250-3269]
        ...

    @app.route("/metrics", methods=["GET"])
    def metrics():
        # [exact body from app.py lines 3272-3335]
        ...

    @app.route("/test-deepseek")
    def test_deepseek():
        result = test_deepseek_connection()
        return jsonify({"result": result})

    @app.route("/validate_spec", methods=["POST"])
    def validate_spec_endpoint():
        # [exact body from app.py lines 3336-3343]
        ...

    @app.route("/repair_spec", methods=["POST"])
    def repair_spec_endpoint():
        # [exact body from app.py lines 3344-3390]
        ...

    @app.route("/artifact/<artifact_id>", methods=["GET"])
    def get_artifact(artifact_id):
        # [exact body from app.py lines 3391-3401]
        ...

    @app.route("/template/complex_demo", methods=["GET"])
    def get_complex_demo_template():
        # [exact body from app.py lines 3402-3419]
        ...

    @app.route("/analyze", methods=["POST"])
    def analyze():
        # [exact body from app.py lines 3420-3487]
        ...

    @app.route("/generate", methods=["POST"])
    def generate():
        # [exact body from app.py lines 4530-4641]
        ...

    @app.route("/download/<path:filename>")
    def download_file(filename):
        return send_from_directory(GENERATED_DIR, filename, as_attachment=True)
```

Copy each route body verbatim. Note the `/test-deepseek` handler moves into `routes.py` (was at line 2979 in `app.py`).

- [ ] **Step 2: Slim down `app.py` to the final form**

After removing all routes and remaining code, `app.py` should contain:

```python
"""Dify Auto-Agent — Flask application entry point."""
import os
from flask import Flask
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# ---- Config ----
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
FALLBACK_API_KEY = os.getenv("FALLBACK_API_KEY", "")
FALLBACK_BASE_URL = os.getenv("FALLBACK_BASE_URL", "")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "")
DIFY_API_URL = os.getenv("DIFY_API_URL", "").rstrip("/")
DIFY_API_KEY = os.getenv("DIFY_API_KEY", "")
DIFY_CONSOLE_URL = os.getenv("DIFY_CONSOLE_URL", "").rstrip("/")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YAML_TEMPLATE_DIR = os.path.join(BASE_DIR, "yaml_templates")
GENERATED_DIR = os.path.join(BASE_DIR, "generated")
ARTIFACT_DIR = os.path.join(GENERATED_DIR, "artifacts")

os.makedirs(GENERATED_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# ---- Wire module config ----
import utils
utils.ARTIFACT_DIR = ARTIFACT_DIR

import llm_client
import yaml_compiler as yc
yc.YAML_TEMPLATE_DIR = YAML_TEMPLATE_DIR
yc.DIFY_API_URL = DIFY_API_URL
yc.DIFY_API_KEY = DIFY_API_KEY
yc.DIFY_CONSOLE_URL = DIFY_CONSOLE_URL

import routes
routes.GENERATED_DIR = GENERATED_DIR
routes.YAML_TEMPLATE_DIR = YAML_TEMPLATE_DIR
routes.DIFY_API_URL = DIFY_API_URL
routes.DIFY_CONSOLE_URL = DIFY_CONSOLE_URL
routes.register_routes(app)

# ---- Bootstrap ----
llm_client._refresh_model_runtime(force=True)

if __name__ == "__main__":
    app.run(debug=True)
```

Remove all dead imports and stale code from the original `app.py`.

- [ ] **Step 3: Run tests**

Run: `pytest tests/ -v`
Expected: all tests PASS.

- [ ] **Step 4: Run smoke test**

Start the app: `python app.py`
Run smoke test in another terminal: `python smoke_test_run.py`
Expected: smoke test passes (requires app running).

- [ ] **Step 5: Commit**

```bash
git add routes.py app.py
git commit -m "refactor: extract routes.py, slim app.py to entry point"
```

---

### Task 9: Final cleanup and verification

**Files:**
- Clean up root directory debug scripts

- [ ] **Step 1: Move debug scripts to a `scripts/` directory**

```bash
mkdir -p scripts
git mv debug_analyze_spec.py scripts/
git mv debug_generate_response.py scripts/
git mv test_analyze.py scripts/
git mv analyze_generated_yaml.py scripts/
git mv smoke_test_run.py scripts/
```

- [ ] **Step 2: Update any internal path references if broken**

Check that `smoke_test_run.py` has no hardcoded paths that would break from the move. If it references local files, update.

- [ ] **Step 3: Run full test suite**

Run: `pytest tests/ -v`
Expected: all tests PASS.

- [ ] **Step 4: Final review — verify file structure**

Expected project structure:
```
app.py                  # ~50 lines, entry point
routes.py               # ~300 lines
llm_client.py           # ~190 lines
spec_analysis.py        # ~450 lines
spec_normalization.py   # ~600 lines
spec_validation.py      # ~250 lines
yaml_compiler.py        # ~950 lines
legacy.py               # ~700 lines
utils.py                # ~120 lines
scripts/                # debug/dev scripts
tests/
templates/
static/
yaml_templates/
```

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "chore: move debug scripts to scripts/, final cleanup"
```

---

## Post-Plan Verification Checklist

After all tasks are complete:

1. `pytest tests/ -v` — all tests pass
2. `python app.py` — app starts without import errors
3. `curl http://localhost:5000/health` — returns JSON with model status
4. No `import` errors in any module
5. No circular imports
6. Dead code list confirmed removed: grep for `llm_analyze_requirement`, `build_branching_config`, `legacy_classify_intent`, etc. returns nothing
