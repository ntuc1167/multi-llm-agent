"""CLI for multi-llm-agent.

Usage (run from the project root):
    python -m multi_llm_agent.cli route "prompt" [--model NAME]
    python -m multi_llm_agent.cli chain "prompt" [--draft X --review Y --revise Z] [--rounds N]
    python -m multi_llm_agent.cli compare "prompt" [--providers a,b]
    python -m multi_llm_agent.cli chat [--provider NAME]

Providers come from config.json (copy config.example.json) or, if there is
no config file, from the DEEPSEEK_API_KEY environment variable.
"""
from __future__ import annotations

import argparse
import sys

from . import chain as chain_mod
from . import compare as compare_mod
from .providers import ProviderError, load_providers
from .router import estimate_cost_cny, route


def _pick(providers, names):
    """Pick providers by name, in the order given. Raises on unknown names."""
    if not names:
        return list(providers.values())
    picked = []
    for name in names:
        if name not in providers:
            raise ProviderError(
                f"沒有這個 provider：{name!r}，可用：{', '.join(providers)}"
            )
        picked.append(providers[name])
    return picked


def _print_result(result):
    print(result.text)
    print()
    print(f"[{result.provider} / {result.model}] "
          f"{result.total_tokens} tokens，{result.elapsed_seconds:.1f}s")


def _resolve_model(providers, model):
    """Resolve --model to a provider: match by provider name, then by model id."""
    if model in providers:
        return providers[model]
    for provider in providers.values():
        if provider.model == model:
            return provider
    raise ProviderError(
        f"沒有這個模型：{model!r}，可用 provider：{', '.join(providers)}"
        f"（或 model：{', '.join(p.model for p in providers.values())}）"
    )


def cmd_route(args, providers):
    if args.model:
        chosen = _resolve_model(providers, args.model)
        decision = route(args.prompt, override=chosen.name)
    else:
        decision = route(args.prompt)
        chosen = providers.get(decision.provider)
        if chosen is None:
            raise ProviderError(
                f"路由選了 {decision.provider!r}，但設定裡沒有它。"
                f"可用：{', '.join(providers)}"
            )
    print(f"路由：{decision.provider}（{decision.reason}）")
    for detail in decision.details:
        print(f"  - {detail}")
    result = chosen.chat([{"role": "user", "content": args.prompt}])
    _print_result(result)
    cost = estimate_cost_cny(result.model, result.prompt_tokens,
                             result.completion_tokens)
    if cost is not None:
        print(f"約 {cost:.4f} 元人民幣（依 DeepSeek 尖峰價估算，僅供參考）")


def cmd_chain(args, providers):
    def get(name, role):
        if name not in providers:
            raise ProviderError(
                f"{role} 指定的 provider {name!r} 不存在，可用：{', '.join(providers)}"
            )
        return providers[name]

    drafter = get(args.draft, "起草")
    reviewer = get(args.review, "審稿")
    reviser = get(args.revise, "修改") if args.revise else drafter
    result = chain_mod.run_chain(args.prompt, drafter, reviewer, reviser,
                                 rounds=args.rounds)
    print(chain_mod.format_chain(result))


def cmd_compare(args, providers):
    names = args.providers.split(",") if args.providers else None
    picked = _pick(providers, names)
    results = compare_mod.run_compare(args.prompt, picked)
    print(compare_mod.format_compare(results))


def cmd_chat(args, providers):
    name = args.provider or "deepseek-flash"
    if name not in providers:
        raise ProviderError(f"沒有這個 provider：{name!r}，可用：{', '.join(providers)}")
    provider = providers[name]
    print(f"開始對話：{provider.name} / {provider.model}（輸入 /exit 離開，/reset 清除對話）")
    history = []
    while True:
        try:
            user = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再見。")
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            print("再見。")
            break
        if user == "/reset":
            history = []
            print("（對話已清除）")
            continue
        history.append({"role": "user", "content": user})
        try:
            result = provider.chat(history)
        except ProviderError as e:
            print(f"錯誤：{e}")
            history.pop()
            continue
        history.append({"role": "assistant", "content": result.text})
        print(f"{provider.name}：{result.text}")
        print(f"（{result.total_tokens} tokens，{result.elapsed_seconds:.1f}s）")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="multi-llm-agent",
        description="輕量多模型 AI agent：路由、串聯、比較、對話",
    )
    parser.add_argument("--config", default=None,
                        help="設定檔路徑（預設：config.json，若無則用環境變數）")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("route", help="依任務難易自動選模型回答")
    p.add_argument("prompt")
    p.add_argument("--model", default=None, help="手動指定 provider，跳過路由")
    p.set_defaults(func=cmd_route)

    p = sub.add_parser("chain", help="起草 → 審稿 → 修改，串聯多個模型")
    p.add_argument("prompt")
    p.add_argument("--draft", default="deepseek-flash", help="起草模型（預設 deepseek-flash）")
    p.add_argument("--review", default="deepseek-pro", help="審稿模型（預設 deepseek-pro）")
    p.add_argument("--revise", default=None, help="修改模型（預設同起草）")
    p.add_argument("--rounds", type=int, default=1, help="審稿+修改輪數（預設 1）")
    p.set_defaults(func=cmd_chain)

    p = sub.add_parser("compare", help="同一個問題跑多個模型並排比較")
    p.add_argument("prompt")
    p.add_argument("--providers", default=None,
                   help="用逗號分隔的 provider 名稱（預設全部）")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("chat", help="單模型對話")
    p.add_argument("--provider", default="deepseek-flash")
    p.set_defaults(func=cmd_chat)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        providers = load_providers(args.config)
    except (ProviderError, FileNotFoundError, KeyError) as e:
        print(f"設定錯誤：{e}", file=sys.stderr)
        return 1
    try:
        args.func(args, providers)
    except ProviderError as e:
        print(f"錯誤：{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
