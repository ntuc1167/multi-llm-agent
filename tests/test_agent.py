"""Tests for multi-llm-agent. Run: python -m unittest discover -s tests -v

All tests use mock providers / mocked HTTP, so no API key or network is needed.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from multi_llm_agent import chain as chain_mod
from multi_llm_agent import compare as compare_mod
from multi_llm_agent import router as router_mod
from multi_llm_agent.providers import (
    ChatResult,
    OpenAICompatibleProvider,
    Provider,
    ProviderError,
    load_providers,
    provider_from_entry,
)


class MockProvider(Provider):
    """Deterministic stand-in for a real LLM backend."""

    def __init__(self, name, model=None, reply=None, prompt_tokens=10,
                 completion_tokens=20, delay=0.0, fail=False):
        self.name = name
        self.model = model or name
        self.reply = reply if reply is not None else f"[{name}] 模擬回覆"
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.delay = delay
        self.fail = fail
        self.calls = []  # every messages list this provider received

    def chat(self, messages, temperature=None):
        self.calls.append(list(messages))
        if self.fail:
            raise ProviderError(f"{self.name} 模擬失敗")
        import time
        if self.delay:
            time.sleep(self.delay)
        return ChatResult(
            text=self.reply,
            model=self.model,
            provider=self.name,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.prompt_tokens + self.completion_tokens,
            elapsed_seconds=self.delay,
        )


class TestRouter(unittest.TestCase):
    def test_simple_prompt_goes_fast(self):
        decision = router_mod.route("你好")
        self.assertEqual(decision.provider, "deepseek-flash")
        self.assertTrue(decision.reason)
        self.assertLess(decision.score, 2)

    def test_code_prompt_goes_strong(self):
        decision = router_mod.route(
            "寫一個 Python 程式實作快速排序，並解釋時間複雜度，附上測試案例"
        )
        self.assertEqual(decision.provider, "deepseek-pro")
        self.assertGreaterEqual(decision.score, 2)
        self.assertTrue(decision.details)

    def test_long_prompt_goes_strong(self):
        decision = router_mod.route("請幫我分析。" * 150)
        self.assertEqual(decision.provider, "deepseek-pro")

    def test_override_wins(self):
        decision = router_mod.route("你好", override="deepseek-pro")
        self.assertEqual(decision.provider, "deepseek-pro")
        self.assertIn("手動指定", decision.reason)

    def test_cost_table_pro_costs_more_than_flash(self):
        flash = router_mod.estimate_cost_cny("deepseek-flash", 1000, 1000)
        pro = router_mod.estimate_cost_cny("deepseek-v4-pro", 1000, 1000)
        self.assertIsNotNone(flash)
        self.assertIsNotNone(pro)
        self.assertGreater(pro, flash)
        self.assertIsNone(router_mod.estimate_cost_cny("unknown-model", 1, 1))


class TestChain(unittest.TestCase):
    def test_chain_order_and_content(self):
        drafter = MockProvider("deepseek-flash", reply="草稿：遞迴就是函式呼叫自己。")
        reviewer = MockProvider("deepseek-pro", reply="問題：沒有舉例，定義不完整。")
        reviser = MockProvider("deepseek-flash", reply="定稿：遞迴就是函式呼叫自己，例如算階乘。")
        result = chain_mod.run_chain("解釋遞迴", drafter, reviewer, reviser)
        self.assertEqual([s.role for s in result.steps],
                         ["draft", "review", "revise"])
        self.assertEqual(result.draft, "草稿：遞迴就是函式呼叫自己。")
        self.assertEqual(result.critique, "問題：沒有舉例，定義不完整。")
        self.assertEqual(result.final, "定稿：遞迴就是函式呼叫自己，例如算階乘。")
        # The reviewer must have seen the draft, and the reviser the critique.
        self.assertIn("草稿", reviewer.calls[0][-1]["content"])
        self.assertIn("問題", reviser.calls[0][-1]["content"])
        self.assertEqual(result.total_tokens, 3 * 30)

    def test_chain_defaults_reviser_to_drafter(self):
        drafter = MockProvider("deepseek-flash", reply="草稿")
        reviewer = MockProvider("deepseek-pro", reply="意見")
        result = chain_mod.run_chain("題目", drafter, reviewer)
        self.assertEqual(len(drafter.calls), 2)  # draft + revise
        self.assertEqual(result.final, "草稿")

    def test_chain_multiple_rounds(self):
        drafter = MockProvider("deepseek-flash", reply="草稿")
        reviewer = MockProvider("deepseek-pro", reply="意見")
        result = chain_mod.run_chain("題目", drafter, reviewer, rounds=2)
        self.assertEqual(len(result.steps), 1 + 2 * 2)  # draft + 2x(review+revise)


class TestCompare(unittest.TestCase):
    def test_compare_runs_all_and_keeps_order(self):
        a = MockProvider("deepseek-flash", reply="A 的答案")
        b = MockProvider("deepseek-pro", reply="B 的答案")
        results = compare_mod.run_compare("問題", [b, a])
        self.assertEqual([r.provider for r in results],
                         ["deepseek-pro", "deepseek-flash"])
        self.assertEqual([r.text for r in results], ["B 的答案", "A 的答案"])
        for r in results:
            self.assertEqual(r.total_tokens, 30)

    def test_compare_survives_one_failure(self):
        ok = MockProvider("deepseek-flash", reply="正常")
        bad = MockProvider("deepseek-pro", fail=True)
        results = compare_mod.run_compare("問題", [ok, bad])
        self.assertEqual(results[0].text, "正常")
        self.assertTrue(results[1].text.startswith("[錯誤]"))

    def test_format_compare_contains_both(self):
        results = compare_mod.run_compare(
            "問題",
            [MockProvider("deepseek-flash", reply="甲"),
             MockProvider("deepseek-pro", reply="乙")],
        )
        out = compare_mod.format_compare(results)
        self.assertIn("deepseek-flash", out)
        self.assertIn("deepseek-pro", out)
        self.assertIn("甲", out)
        self.assertIn("乙", out)


class TestProviderHttp(unittest.TestCase):
    def _fake_response(self, body):
        response = mock.MagicMock()
        response.read.return_value = json.dumps(body).encode("utf-8")
        response.__enter__.return_value = response
        response.__exit__.return_value = False
        return response

    def test_chat_posts_correct_request_and_parses_usage(self):
        body = {
            "choices": [{"message": {"content": "你好"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7,
                      "total_tokens": 12},
        }
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return self._fake_response(body)

        provider = OpenAICompatibleProvider(
            "deepseek-flash", "https://api.deepseek.com/v1",
            "deepseek-flash", api_key="test-key")
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            result = provider.chat([{"role": "user", "content": "你好"}])
        self.assertEqual(captured["url"],
                         "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(captured["body"]["model"], "deepseek-flash")
        self.assertEqual(captured["body"]["messages"],
                         [{"role": "user", "content": "你好"}])
        self.assertEqual(result.text, "你好")
        self.assertEqual(result.total_tokens, 12)

    def test_http_error_becomes_provider_error(self):
        import urllib.error

        def fake_urlopen(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url, 401, "Unauthorized", {}, None)

        provider = OpenAICompatibleProvider(
            "deepseek-flash", "https://api.deepseek.com/v1",
            "deepseek-flash", api_key="bad")
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(ProviderError) as ctx:
                provider.chat([{"role": "user", "content": "hi"}])
        self.assertIn("401", str(ctx.exception))


class TestConfig(unittest.TestCase):
    def test_provider_from_entry_reads_key_from_env(self):
        with mock.patch.dict(os.environ, {"MY_TEST_KEY": "secret-123"}):
            provider = provider_from_entry({
                "name": "test", "base_url": "https://example.com/v1",
                "model": "m", "api_key_env": "MY_TEST_KEY",
            })
        self.assertEqual(provider.api_key, "secret-123")

    def test_provider_from_entry_missing_env_raises(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ProviderError):
                provider_from_entry({
                    "name": "test", "base_url": "https://example.com/v1",
                    "model": "m", "api_key_env": "MY_TEST_KEY",
                })

    def test_load_providers_from_config_file(self):
        config = {"providers": [
            {"name": "a", "base_url": "https://a.example/v1",
             "model": "ma", "api_key_env": "KEY_A"},
            {"name": "ollama", "base_url": "http://localhost:11434/v1",
             "model": "llama3.1", "api_key_env": None},
        ]}
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(config, f)
            path = f.name
        try:
            with mock.patch.dict(os.environ, {"KEY_A": "k"}):
                providers = load_providers(path)
            self.assertEqual(set(providers), {"a", "ollama"})
            self.assertEqual(providers["a"].api_key, "k")
            self.assertEqual(providers["ollama"].api_key, "")
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
