"""Rule-based routing: pick a model by task difficulty.

This is deliberately NOT an "AI judgement". It scores the prompt with
transparent rules (length, keywords, code blocks, question count) and picks
the fast/cheap model for simple tasks and the strong model for hard ones.
The score, the rules that fired, and the reason are always returned, so the
choice is explainable. ``--model`` always overrides the routing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Keywords that suggest a harder task (matched case-insensitively; the
# Chinese ones are unaffected by lower()).
COMPLEX_KEYWORDS = (
    "程式", "代碼", "code", "演算法", "架構", "設計", "證明", "分析",
    "比較", "推理", "數學", "論文", "報告", "專案", "除錯",
    "debug", "重構", "最佳化", "法律", "合約", "翻譯",
    "企劃", "策略", "評論", "批判", "哲學",
)

# Approximate prices, CNY per 1M tokens (DeepSeek docs, 2026-11-29, peak).
# Prices change: check the provider's pricing page before quoting.
COSTS = {
    "deepseek-flash": {"input": 2.0, "output": 8.0},
    "deepseek-v4-pro": {"input": 9.0, "output": 27.0},
}


@dataclass
class RouteDecision:
    provider: str
    reason: str
    score: int
    details: list = field(default_factory=list)


def difficulty_score(prompt):
    """Score prompt difficulty. Returns (score, details)."""
    score = 0
    details = []
    text = prompt or ""
    length = len(text)
    if length > 600:
        score += 3
        details.append(f"長度 {length} 字 (+3)")
    elif length > 200:
        score += 2
        details.append(f"長度 {length} 字 (+2)")
    elif length > 60:
        score += 1
        details.append(f"長度 {length} 字 (+1)")
    hits = [kw for kw in COMPLEX_KEYWORDS if kw.lower() in text.lower()]
    if hits:
        score += 2
        details.append(f"複雜關鍵字：{', '.join(hits[:5])} (+2)")
    if "```" in text:
        score += 2
        details.append("含程式碼區塊 (+2)")
    questions = text.count("?") + text.count("？")
    if questions >= 3:
        score += 1
        details.append(f"{questions} 個問句 (+1)")
    return score, details


def route(prompt, fast="deepseek-flash", strong="deepseek-pro",
          threshold=2, override=None):
    """Pick a provider name for ``prompt``.

    ``override`` (from --model) always wins. Otherwise score >= threshold
    goes to the strong model, below it to the fast model.
    """
    if override:
        return RouteDecision(
            provider=override,
            reason="手動指定 --model，不走路由規則",
            score=0,
            details=[],
        )
    score, details = difficulty_score(prompt)
    if score >= threshold:
        return RouteDecision(
            provider=strong,
            reason=f"難度分數 {score} >= 門檻 {threshold}，用較強的模型",
            score=score,
            details=details,
        )
    return RouteDecision(
        provider=fast,
        reason=f"難度分數 {score} < 門檻 {threshold}，用快又便宜的模型",
        score=score,
        details=details,
    )


def estimate_cost_cny(provider_name, prompt_tokens, completion_tokens):
    """Rough cost in CNY from the price table above. Returns None if unknown."""
    prices = COSTS.get(provider_name)
    if not prices:
        return None
    return (prompt_tokens * prices["input"]
            + completion_tokens * prices["output"]) / 1_000_000
