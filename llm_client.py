import os
import time
from typing import Any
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
DIFY_API_URL = os.getenv("DIFY_API_URL", "").rstrip("/")
DIFY_API_KEY = os.getenv("DIFY_API_KEY", "")
DIFY_CONSOLE_URL = os.getenv("DIFY_CONSOLE_URL", "").rstrip("/")

BROKEN_LOCAL_PROXY = "http://127.0.0.1:9"
PROXY_ENV_KEYS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")
MODEL_CHECK_INTERVAL_SECONDS = 30


def _has_broken_local_proxy() -> bool:
    for key in PROXY_ENV_KEYS:
        value = (os.getenv(key) or "").strip().lower()
        if value.startswith(BROKEN_LOCAL_PROXY):
            return True
    return False


def _build_openai_client(api_key: str, base_url: str) -> OpenAI | None:
    if not api_key:
        return None
    # Some environments inject invalid localhost proxy settings.
    trust_env = not _has_broken_local_proxy()
    http_client = httpx.Client(trust_env=trust_env, timeout=120.0)
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        http_client=http_client
    )


def _build_model_clients() -> dict[str, dict]:
    clients: dict[str, dict] = {}
    deepseek_client = _build_openai_client(DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL)
    if deepseek_client:
        clients["deepseek"] = {
            "client": deepseek_client,
            "model": DEEPSEEK_MODEL,
            "base_url": DEEPSEEK_BASE_URL,
            "configured": True,
        }

    if FALLBACK_API_KEY and FALLBACK_MODEL and FALLBACK_BASE_URL:
        fallback_client = _build_openai_client(FALLBACK_API_KEY, FALLBACK_BASE_URL)
        if fallback_client:
            clients["fallback"] = {
                "client": fallback_client,
                "model": FALLBACK_MODEL,
                "base_url": FALLBACK_BASE_URL,
                "configured": True,
            }
    return clients


MODEL_RUNTIME: dict[str, Any] = {
    "clients": _build_model_clients(),
    "active_provider": None,
    "active_model": None,
    "model_ready": False,
    "last_check_ts": 0.0,
    "last_error": "",
    "provider_status": {},
}


def _ping_model_client(client: OpenAI, model: str) -> tuple[bool, str]:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "ping"}],
            temperature=0,
            max_tokens=8,
        )
        content = (response.choices[0].message.content or "").strip()
        return True, content or "ok"
    except Exception as e:
        return False, str(e)


def _refresh_model_runtime(force: bool = False):
    now = time.time()
    if (not force) and MODEL_RUNTIME["last_check_ts"] and (now - MODEL_RUNTIME["last_check_ts"] < MODEL_CHECK_INTERVAL_SECONDS):
        return

    MODEL_RUNTIME["last_check_ts"] = now
    MODEL_RUNTIME["active_provider"] = None
    MODEL_RUNTIME["active_model"] = None
    MODEL_RUNTIME["model_ready"] = False
    MODEL_RUNTIME["last_error"] = ""
    provider_status: dict[str, Any] = {}

    provider_order = ["deepseek", "fallback"]
    for provider in provider_order:
        provider_info = MODEL_RUNTIME["clients"].get(provider)
        if not provider_info:
            provider_status[provider] = {"configured": False, "ready": False, "message": "not_configured"}
            continue
        ok, message = _ping_model_client(provider_info["client"], provider_info["model"])
        provider_status[provider] = {
            "configured": True,
            "ready": ok,
            "message": message,
            "model": provider_info["model"],
            "base_url": provider_info["base_url"],
        }
        if ok and not MODEL_RUNTIME["active_provider"]:
            MODEL_RUNTIME["active_provider"] = provider
            MODEL_RUNTIME["active_model"] = provider_info["model"]
            MODEL_RUNTIME["model_ready"] = True

    if not MODEL_RUNTIME["model_ready"]:
        errors = [f"{name}: {info.get('message', 'unavailable')}" for name, info in provider_status.items() if info.get("configured")]
        MODEL_RUNTIME["last_error"] = "; ".join(errors) if errors else "未配置任何可用模型"
    MODEL_RUNTIME["provider_status"] = provider_status


def _get_active_model_client(force_refresh: bool = False) -> tuple[OpenAI | None, str | None]:
    _refresh_model_runtime(force=force_refresh)
    if not MODEL_RUNTIME["model_ready"]:
        return None, None
    provider = MODEL_RUNTIME["active_provider"]
    provider_info = MODEL_RUNTIME["clients"].get(provider, {})
    return provider_info.get("client"), provider_info.get("model")


def _model_required_error_payload() -> dict:
    _refresh_model_runtime(force=True)
    return {
        "error": "当前无可用模型，分析/生成已阻断。请先配置并确保至少一个模型可连通。",
        "code": "MODEL_UNAVAILABLE",
        "guidance": [
            "在 .env 配置 DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL",
            "或配置 FALLBACK_API_KEY / FALLBACK_BASE_URL / FALLBACK_MODEL",
            "检查代理与网络；如存在无效代理请移除 HTTP_PROXY/HTTPS_PROXY",
            "配置后重启服务并访问 /health 确认 model_ready=true",
        ],
        "provider_status": MODEL_RUNTIME.get("provider_status", {}),
        "last_error": MODEL_RUNTIME.get("last_error", ""),
    }


def model_ready() -> bool:
    client, _ = _get_active_model_client()
    return client is not None


def call_llm_chat(messages: list[dict], temperature: float = 0.0, max_tokens: int | None = None) -> str:
    client, model = _get_active_model_client(force_refresh=True)
    if not client or not model:
        raise ValueError("MODEL_UNAVAILABLE")

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    response = client.chat.completions.create(**kwargs)
    return (response.choices[0].message.content or "").strip()


def test_deepseek_connection() -> str:
    _refresh_model_runtime(force=True)
    if not MODEL_RUNTIME.get("clients", {}).get("deepseek"):
        return "未检测到 DeepSeek 配置"
    status = MODEL_RUNTIME.get("provider_status", {}).get("deepseek", {})
    if status.get("ready"):
        return "DeepSeek 连接成功"
    return f"DeepSeek 调用失败: {status.get('message', 'unknown')}"


def get_proxy_env_snapshot() -> dict:
    snapshot = {}
    for key in PROXY_ENV_KEYS:
        value = os.getenv(key)
        if value:
            snapshot[key] = value
    return snapshot


def get_asset_version() -> str:
    app_js = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "app.js")
    style_css = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "style.css")
    newest = max(
        os.path.getmtime(app_js) if os.path.exists(app_js) else 0,
        os.path.getmtime(style_css) if os.path.exists(style_css) else 0,
    )
    return str(int(newest))


_refresh_model_runtime(force=True)
deepseek_client = MODEL_RUNTIME["clients"].get("deepseek", {}).get("client")
