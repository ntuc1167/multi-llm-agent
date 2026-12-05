"""Providers: OpenAI-compatible chat backends.

Every provider speaks the OpenAI ``/chat/completions`` protocol, so any
backend with an OpenAI-compatible endpoint works (DeepSeek, OpenAI, Gemini,
Ollama, ...). API keys are never stored in files: they come from environment
variables, resolved at runtime from ``config.json`` / presets.

Standard library only (urllib).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class ChatResult:
    """One completed chat call."""

    text: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    elapsed_seconds: float = 0.0


class ProviderError(Exception):
    """Raised when a provider call fails (auth, network, bad response)."""


class Provider:
    """Minimal interface every provider must implement."""

    name: str = "base"
    model: str = ""

    def chat(self, messages, temperature=None):
        """Send ``messages`` (list of {"role", "content"}) and return a ChatResult."""
        raise NotImplementedError


class OpenAICompatibleProvider(Provider):
    """Any backend speaking the OpenAI ``/chat/completions`` protocol."""

    def __init__(self, name, base_url, model, api_key="", timeout=120):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def chat(self, messages, temperature=None):
        url = self.base_url + "/chat/completions"
        payload = {"model": self.model, "messages": list(messages)}
        if temperature is not None:
            payload["temperature"] = temperature
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", "Bearer " + self.api_key)
        started = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            raise ProviderError(f"{self.name}: HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise ProviderError(f"{self.name}: {e}") from e
        elapsed = time.monotonic() - started
        try:
            text = body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"{self.name}: unexpected response: {body}") from e
        usage = body.get("usage") or {}
        return ChatResult(
            text=text,
            model=self.model,
            provider=self.name,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            total_tokens=int(usage.get("total_tokens", 0)),
            elapsed_seconds=elapsed,
        )


# Built-in presets. "api_key_env" names the environment variable the key is
# read from at runtime; None means the backend needs no key (local Ollama).
PRESETS = {
    "deepseek-flash": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-flash",
        "api_key_env": "DEEPSEEK_API_KEY",
        "note": "DeepSeek-V4.1-Flash-1017：快又便宜",
    },
    "deepseek-pro": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-v4-pro",
        "api_key_env": "DEEPSEEK_API_KEY",
        "note": "DeepSeek-V4-Pro-0813：較強",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "api_key_env": "OPENAI_API_KEY",
        "note": "OpenAI 範例模型，可在設定檔改 model",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash",
        "api_key_env": "GEMINI_API_KEY",
        "note": "Gemini OpenAI 相容端點，範例模型，可在設定檔改 model",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "llama3.1",
        "api_key_env": None,
        "note": "本機 Ollama，免金鑰，需先在本機跑 ollama serve",
    },
}


def provider_from_entry(entry):
    """Build a provider from one config entry.

    Entry keys: name, base_url, model, api_key_env (optional).
    The key is read from the named environment variable, never from the file.
    """
    name = entry["name"]
    api_key_env = entry.get("api_key_env")
    api_key = ""
    if api_key_env:
        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise ProviderError(
                f"provider {name!r} 需要環境變數 {api_key_env}，目前未設定。"
                f"請先 export {api_key_env}=<你的金鑰> 再執行。"
            )
    return OpenAICompatibleProvider(
        name=name,
        base_url=entry["base_url"],
        model=entry["model"],
        api_key=api_key,
    )


def provider_from_preset(name):
    """Build a provider from a built-in preset (key still from env var)."""
    if name not in PRESETS:
        raise ProviderError(f"沒有這個 preset：{name!r}，可用：{', '.join(PRESETS)}")
    preset = PRESETS[name]
    return provider_from_entry(
        {
            "name": name,
            "base_url": preset["base_url"],
            "model": preset["model"],
            "api_key_env": preset["api_key_env"],
        }
    )


def load_providers(config_path=None):
    """Load providers from a JSON config file, or from env vars + presets.

    Config file format (see config.example.json):
        {"providers": [{"name": ..., "base_url": ..., "model": ...,
                        "api_key_env": "DEEPSEEK_API_KEY"}, ...]}

    If no config file is found, DeepSeek presets are built from DEEPSEEK_API_KEY.
    Returns a dict: provider name -> Provider.
    """
    path = config_path
    if path is None:
        path = "config.json" if os.path.exists("config.json") else None
    if path is not None:
        with open(path, encoding="utf-8") as f:
            config = json.load(f)
        providers = {}
        for entry in config.get("providers", []):
            providers[entry["name"]] = provider_from_entry(entry)
        if not providers:
            raise ProviderError(f"{path} 裡沒有設定任何 provider")
        return providers
    # No config file: fall back to DeepSeek presets from the environment.
    if os.environ.get("DEEPSEEK_API_KEY"):
        return {
            name: provider_from_preset(name)
            for name in ("deepseek-flash", "deepseek-pro")
        }
    raise ProviderError(
        "找不到可用的 provider：請設定 DEEPSEEK_API_KEY 環境變數，"
        "或複製 config.example.json 為 config.json 並依說明設定。"
    )
