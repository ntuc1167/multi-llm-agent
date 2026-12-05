"""Chain mode: draft -> review -> revise.

One model drafts, another (or the same) model reviews the draft and lists
problems, then a model revises it into a final version. ``rounds`` repeats
the review+revise loop. Every step records its model, tokens and time, so
the whole chain is auditable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

REVIEW_SYSTEM = (
    "你是嚴格的審稿者。針對以下草稿，條列指出問題（正確性、完整性、"
    "表達是否清楚），不要直接重寫全文。"
)
REVISE_SYSTEM = (
    "你是寫作者。根據審稿意見修改以下草稿，輸出定稿全文，"
    "不要解釋修改過程。"
)


@dataclass
class ChainStep:
    role: str  # draft / review / revise
    provider: str
    model: str
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    elapsed_seconds: float = 0.0


@dataclass
class ChainResult:
    draft: str
    critique: str
    final: str
    steps: list = field(default_factory=list)

    @property
    def total_tokens(self):
        return sum(s.total_tokens for s in self.steps)

    @property
    def elapsed_seconds(self):
        return sum(s.elapsed_seconds for s in self.steps)


def _step(role, result):
    return ChainStep(
        role=role,
        provider=result.provider,
        model=result.model,
        text=result.text,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
        elapsed_seconds=result.elapsed_seconds,
    )


def run_chain(prompt, drafter, reviewer, reviser=None, rounds=1):
    """Run draft -> review -> revise. Returns a ChainResult.

    ``reviser`` defaults to the drafter. ``rounds`` repeats review+revise;
    the last revised text is the final version.
    """
    if reviser is None:
        reviser = drafter
    steps = []

    draft_result = drafter.chat([{"role": "user", "content": prompt}])
    steps.append(_step("draft", draft_result))
    current = draft_result.text
    critique = ""
    for _ in range(max(1, rounds)):
        review_result = reviewer.chat([
            {"role": "system", "content": REVIEW_SYSTEM},
            {"role": "user", "content": current},
        ])
        steps.append(_step("review", review_result))
        critique = review_result.text
        revise_result = reviser.chat([
            {"role": "system", "content": REVISE_SYSTEM},
            {"role": "user", "content": f"草稿：\n{current}\n\n審稿意見：\n{critique}"},
        ])
        steps.append(_step("revise", revise_result))
        current = revise_result.text
    return ChainResult(
        draft=draft_result.text,
        critique=critique,
        final=current,
        steps=steps,
    )


def format_chain(result):
    """Human-readable rendering of a chain run."""
    lines = []
    for step in result.steps:
        lines.append(
            f"--- [{step.role}] {step.provider} / {step.model} "
            f"({step.total_tokens} tokens, {step.elapsed_seconds:.1f}s) ---"
        )
        lines.append(step.text)
        lines.append("")
    lines.append(f"合計：{result.total_tokens} tokens，{result.elapsed_seconds:.1f}s")
    return "\n".join(lines)
