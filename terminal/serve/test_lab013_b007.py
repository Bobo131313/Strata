"""STR-B007: request budget aliases must override shared defaults."""
import threading
import unittest

from serve.server import HOLD_KEY, Service
from serve.test_reasoning_loop_recovery import RecordingEngine, Tokenizer


CAP = 8192
CANONICAL = "reasoning_budget_tokens"


class HoldTokenizer(Tokenizer):
    SPECIALS = [*Tokenizer.SPECIALS, "</think>"]


class BudgetAliasPrecedence(unittest.TestCase):
    def assert_generation_budget(self, request, expected, *, answer_room=False, shared=True):
        tok = HoldTokenizer()
        # A small script fits below every positive budget. Capture the actual
        # hold passed to generation, so a raw sampling field cannot pass this test.
        engine = RecordingEngine(tok, ["Checking.\n</think>\n\nDone."])
        engine.can_hold = True
        service = Service(engine, tok, None)
        service.answer_room = answer_room
        service.reasoning_close_retry = False
        self.assertIsNone(service.shared_path)
        if shared:
            self.assertEqual(service.set_shared({CANONICAL: 4096}), {CANONICAL: 4096})
        request = service.with_shared({"max_completion_tokens": CAP, **request}, "openai")
        ids = tok.encode("<|im_start|>assistant\n<think>\n", parse_special=True)
        events = list(service.run(ids, True, [], request["max_completion_tokens"], request,
                                  threading.Event()))
        done, = [value for kind, value in events if kind == "done"]
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(engine.calls, [(ids, CAP)])
        end_id, = tok.encode("</think>", parse_special=True)
        self.assertEqual(
            [(cap, sampling.get(HOLD_KEY))
             for (_, cap), sampling in zip(engine.calls, engine.sampling_calls)],
            [(CAP, (expected, end_id) if expected is not None else None)],
        )

    def test_b007_t01_request_canonical_overrides_shared(self):
        self.assert_generation_budget({CANONICAL: 512}, 512)

    def test_b007_t02_vllm_alias_overrides_shared(self):
        self.assert_generation_budget({"thinking_token_budget": 512}, 512)

    def test_b007_t03_qwen_alias_overrides_shared(self):
        self.assert_generation_budget({"thinking_budget": 512}, 512)

    def test_b007_t04_llama_cpp_alias_overrides_shared(self):
        self.assert_generation_budget({"thinking_budget_tokens": 512}, 512)

    def test_b007_t05_request_canonical_overrides_request_alias(self):
        self.assert_generation_budget({CANONICAL: 1024, "thinking_token_budget": 512}, 1024)

    def test_b007_t06_alias_zero_disables_explicit_budget(self):
        request = {"thinking_token_budget": 0}
        with self.subTest(answer_room=False):
            self.assert_generation_budget(request, None)
        with self.subTest(answer_room=True):
            self.assert_generation_budget(request, 6144, answer_room=True)  # 8192 minus its answer quarter

    def test_b007_t07_no_request_budget_uses_shared(self):
        self.assert_generation_budget({}, 4096)

    def test_b007_t08_conflicting_aliases_follow_documented_order(self):
        cases = [
            ({"thinking_token_budget": 512, "thinking_budget": 1024,
              "thinking_budget_tokens": 2048}, 512),
            ({"thinking_budget": 1024, "thinking_budget_tokens": 2048}, 1024),
        ]
        for request, expected in cases:
            for shared in (False, True):
                with self.subTest(request=request, shared=shared):
                    self.assert_generation_budget(request, expected, shared=shared)
