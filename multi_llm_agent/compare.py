"""Compare mode: run the same prompt on several models side by side.

Providers run in parallel (ThreadPoolExecutor, stdlib). A provider that
fails does not stop the others: its slot reports the error. Results come
back in the order the providers were given, with elapsed time and token
usage for each.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

from .providers import ChatResult


def _call(provider, prompt, temperature):
    return provider.chat([{"role": "user", "content": prompt}],
                         temperature=temperature)


def run_compare(prompt, providers, temperature=None):
    """Run ``prompt`` on every provider. Returns a list of ChatResult,
    in the same order as ``providers``."""
    results = {}
    with ThreadPoolExecutor(max_workers=max(1, len(providers))) as pool:
        futures = {
            pool.submit(_call, provider, prompt, temperature): provider.name
            for provider in providers
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception as e:  # noqa: BLE001 - one failure must not stop the rest
                provider = next(p for p in providers if p.name == name)
                results[name] = ChatResult(
                    text=f"[錯誤] {e}",
                    model=provider.model,
                    provider=name,
                )
    return [results[p.name] for p in providers]


def format_compare(results):
    """Human-readable rendering of a compare run."""
    lines = []
    for r in results:
        lines.append(
            f"--- {r.provider} / {r.model} "
            f"({r.total_tokens} tokens, {r.elapsed_seconds:.1f}s) ---"
        )
        lines.append(r.text)
        lines.append("")
    return "\n".join(lines)
