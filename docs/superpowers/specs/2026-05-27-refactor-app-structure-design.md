# Refactor app.py into Clean Modules

## Goal

Split the 4650-line monolithic `app.py` into 7 focused modules + 1 slim entry point, remove truly dead legacy code (~500 lines), and move still-used legacy functions into an isolated `legacy.py` for later migration.

## Current State

`app.py` contains ~100 functions across these layers all in one file:

| Layer | Lines | Status |
|-------|-------|--------|
| LLM client management | ~180 | Active |
| Requirement structuring (v2) | ~200 | Active |
| Spec planning (v2) | ~150 | Active |
| Spec validation (v2) | ~175 | Active |
| Spec normalization (v2) | ~600 | Active |
| Analysis pipeline (v2) | ~200 | Active |
| Legacy analysis | ~1100 | Partially used |
| Legacy YAML generation | ~350 | Dead |
| Flask routes | ~300 | Active |
| YAML compilation (v2) | ~920 | Active |

~500 lines of legacy code are truly dead (no callers). ~700 lines of legacy code are still wired into active routes and will be isolated for later migration.

## Target Module Structure

```
app.py                    # Flask app creation, env config, __main__ (~30 lines)
routes.py                 # All 11 route handlers (~200 lines)
llm_client.py             # LLM client lifecycle (~180 lines)
spec_analysis.py          # Requirement structuring -> candidate specs (~450 lines)
spec_normalization.py     # 9 normalization passes (~600 lines)
spec_validation.py        # validate_workflow_spec_v2 only (~250 lines)
yaml_compiler.py          # compile_workflow_spec_to_dify_yaml + helpers (~900 lines)
legacy.py                 # Still-used legacy functions (~700 lines)
utils.py                  # Shared helpers: safe JSON, URL checks, logging (~100 lines)
```

### What each module owns

**`app.py`** — Flask app factory, env var loading, `__main__`, `GENERATED_DIR` setup

**`routes.py`** — All `@app.route` handlers:
- `/`, `/favicon.ico`, `/health`, `/metrics`
- `/analyze`, `/generate`, `/validate_spec`, `/repair_spec`
- `/artifact/<id>`, `/template/complex_demo`, `/download/<path>`
- `/test-deepseek`

**`llm_client.py`** — LLM provider management:
- `_has_broken_local_proxy`, `_build_openai_client`, `_build_model_clients`
- `_ping_model_client`, `_refresh_model_runtime`, `_get_active_model_client`
- `_model_required_error_payload`, `model_ready`, `call_llm_chat`
- `test_deepseek_connection`, `get_proxy_env_snapshot`, `get_asset_version`
- Globals: `MODEL_RUNTIME`, `MODEL_CHECK_INTERVAL_SECONDS`, `BROKEN_LOCAL_PROXY`, `PROXY_ENV_KEYS`

**`spec_analysis.py`** — Requirement parsing + candidate generation + analysis orchestration:
- `_strip_json_code_fence`, `_safe_json_load`, `_safe_json_load_dict`, `_coerce_scene`
- `_normalize_requirement_v2`, `_estimate_complexity_level`, `_candidate_count_for_level`
- `llm_structure_requirement_v2`, `llm_plan_workflow_candidate_v2`
- `llm_repair_workflow_spec_v2`, `_score_candidate_v2`, `_build_candidate_brief`
- `analyze_with_llm_v2`

**`spec_normalization.py`** — Deterministic spec fixes:
- `deterministic_fix_workflow_spec_v2`, `_sorted_edges`, `_pick_default_target_id`
- `_normalize_edge_semantics`, `_ensure_ifelse_branch_edges`, `_prune_invalid_ifelse_outgoing_edges`
- `_insert_variable_aggregators_for_conditional_merges`, `_prune_fail_branch_wrappers`
- `_enforce_fail_branch_budget`, `_prune_orphan_fallback_nodes`, `_wrap_exec_node_with_fail_branch`
- `_prune_redundant_nodes`, `normalize_workflow_spec_v2`

**`spec_validation.py`** — v2 validation only:
- `_tool_url_is_safe`, `_tool_headers_are_safe`, `_has_path`, `_has_cycle`
- `validate_workflow_spec_v2`

**`yaml_compiler.py`** — Dify DSL YAML compilation:
- `compile_workflow_spec_to_dify_yaml` + all compilation helpers
- `validate_compiled_dify_yaml`, `_import_yaml_to_dify`
- `_to_dify_node_type`, `_resolve_source_handle`, `_resolve_target_handle`
- Seed template loading: `load_dify_seed_template`, `load_dify_named_seed`
- LLM prompt building: `_build_llm_prompt`, `_convert_spec_placeholders_to_dify`
- Position layout: `_build_step_branch_map`, `_normalize_branch_y_map`
- Tool/code config resolution
- Imports from `legacy.py`: `build_formatting_prompt`, `build_output_template`, `normalize_output_contract`

**`legacy.py`** — Functions still wired into active routes (isolated for later migration):
- `synthesize_workflow_spec`, `choose_execution_nodes`, `_extract_selection_features`
- `apply_user_config_to_spec`, `_prune_exec_nodes`, `_dedup_edges`
- `normalize_output_contract`, `build_formatting_prompt`, `build_output_template`
- `build_preview_from_spec`, `validate_workflow_spec` (old version)
- `schema_self_check`

**`utils.py`** — Shared infrastructure:
- `_save_artifact`, `_record_analyze_metrics`, `_p95`, `log_event`
- `_new_id`
- Globals: `MAX_NODE_LIMIT`, `SCHEMA_VERSION`, `PROMPT_VERSION`, `PLANNING_MODE`, `RUNTIME_METRICS`

### Dead code deleted

These functions have no callers anywhere and will be removed:

- `llm_analyze_requirement`, `build_branching_config`
- `enrich_spec_to_multistage`, `infer_scene_from_spec`
- `legacy_classify_intent`, `build_followup_text`, `build_followup_text_from_questions`, `build_preview`
- `build_system_prompt`, `generate_yaml_from_template`
- `generate_yaml_content`, `generate_yaml_with_ai`
- `load_template_example`, `llm_generate_yaml`, `validate_generated_yaml`, `llm_repair_yaml`
- `SCENE_TEMPLATES` global (only used by dead template loading code)

## Dependency Graph

```
                    app.py
                       |
                    routes.py
                       |
        ┌──────────────┼──────────────┐
        │              │              │
   spec_analysis   legacy.py     yaml_compiler
        │              │              │
   spec_normaliz.      │              │
        │              │              │
   spec_validation     │              │
        │              │              │
        └──────────────┴──────────────┘
                       |
              ┌────────┴────────┐
              │                 │
          llm_client         utils
```

- `routes.py` is the sole orchestrator — it imports from all modules
- `spec_analysis` imports `llm_client`, `spec_normalization`, `spec_validation`, `utils`
- `spec_normalization` imports only `utils`
- `spec_validation` imports only `utils`
- `yaml_compiler` imports `legacy` (for `build_formatting_prompt`, `build_output_template`, `normalize_output_contract`)
- `legacy` imports `utils`
- `llm_client` imports nothing from the project

All cross-module access uses public functions only. No module accesses another module's `_` prefixed internals.

## State Management

Module-level state stays where it is to minimize diff:

- `MODEL_RUNTIME` lives in `llm_client.py` (mutated by `_refresh_model_runtime`)
- `RUNTIME_METRICS` lives in `utils.py`
- `GENERATED_DIR` lives in `app.py`
- Constants (`MAX_NODE_LIMIT`, `SCHEMA_VERSION`, etc.) live in `utils.py`

No new classes or singletons are introduced. This is a pure structural refactor.

## Implementation Order

Each step must produce a working app with all tests passing:

1. **Create `utils.py`** — extract safe JSON, URL/header checks, constants, metrics/logging
2. **Create `llm_client.py`** — extract LLM client functions + `MODEL_RUNTIME` globals
3. **Create `spec_validation.py`** — extract `validate_workflow_spec_v2` + helpers
4. **Create `spec_normalization.py`** — extract all normalization passes
5. **Create `spec_analysis.py`** — extract `analyze_with_llm_v2` + planning pipeline
6. **Create `legacy.py`** — move still-used legacy functions; delete dead code
7. **Create `yaml_compiler.py`** — extract compilation pipeline
8. **Create `routes.py`** — extract all route handlers
9. **Slim down `app.py`** — keep only config, Flask app creation, `__main__`

## Testing Strategy

All existing tests in `tests/` must pass unchanged after each extraction step. No test modifications are needed since:
- All function signatures and return values remain identical
- Import paths change, but the public API surface does not
- No behavior is added, removed, or modified

`pytest tests/ -v` runs after every extraction step.

## Risks & Mitigations

- **Circular imports**: Resolved by keeping `routes.py` as the top-level importer and never importing between sibling modules (except `yaml_compiler` → `legacy`, which is one-directional)
- **`legacy.py` can't consume `yaml_compiler` helpers**: Accepted. Legacy code continues to work as-is until migration
- **Module-level state mutation**: `MODEL_RUNTIME` and `RUNTIME_METRICS` are singletons mutated by reference. This pattern is preserved to avoid behavioral changes
