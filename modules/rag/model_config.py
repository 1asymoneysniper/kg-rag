import os
from pathlib import Path
from urllib.parse import urlsplit


def approved_external_endpoint(url, model, config):
    """Only the endpoint/model pair approved in this installation's .env can receive evidence."""
    target = str(url).removesuffix("/")
    return (target.startswith("https://") and target == (config.get("HAZOP_APPROVED_LLM_BASE_URL") or "").removesuffix("/")
            and isinstance(model, str) and bool(model) and model == config.get("HAZOP_APPROVED_LLM_MODEL_ID"))


def configured_model(local_model: str | None = None, *, config=None):
    from dotenv import dotenv_values
    from langchain_openai import ChatOpenAI

    if local_model:
        model, url, key = local_model, "http://127.0.0.1:8001/v1", "local"
    else:
        if config is None:
            config = dotenv_values(Path(__file__).resolve().parents[2] / ".env", interpolate=False)
        names = ("LLM_MODEL_ID", "LLM_BASE_URL", "LLM_API_KEY")
        model, url, key = (os.environ.get(k, config.get(k)) for k in names)
        if not all((model, url, key)):
            raise ValueError("请配置 LLM_MODEL_ID、LLM_BASE_URL 和 LLM_API_KEY，或使用 --rules-only")
    approved = not local_model and approved_external_endpoint(url, model, config)
    options = {}
    if local_endpoint(url) or approved:
        import httpx

        options["http_client"] = httpx.Client(trust_env=False, follow_redirects=False)
        options["http_async_client"] = httpx.AsyncClient(trust_env=False, follow_redirects=False)
    return ChatOpenAI(model=model, base_url=url, api_key=key, timeout=90 if approved else 25, max_retries=0, **options)


def local_endpoint(url):
    address = urlsplit(str(url))
    return address.scheme in {"http", "https"} and address.hostname in {"127.0.0.1", "::1"}
