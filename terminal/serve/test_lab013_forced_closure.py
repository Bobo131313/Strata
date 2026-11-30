"""CPU-only checks for a server-controlled close inside Markdown examples."""
import threading
import unittest

from serve.server import REASONING_CLOSE, REASONING_WRAP_UP, Service, openai_chunks, openai_collect
from serve.test_lab013_b006 import CALL, TOOLS
from serve.test_reasoning_loop_recovery import RecordingEngine, Tokenizer


class ForcedClosure(unittest.TestCase):
    def assert_turn(self, fence, *, budget):
        tok = Tokenizer()
        ids = tok.encode("<|im_start|>assistant\n<think>\n", parse_special=True)
        thought = fence + "\n</think>\n" + CALL.replace("blue", "example") + "\nStill thinking."
        answer = "Recovered answer."
        continuation = answer + "\n\n" + CALL
        engine = RecordingEngine(tok, [thought, continuation])
        service = Service(engine, tok, None)
        service.answer_room = False
        service.reasoning_close_retry = not budget
        service.reasoning_loop_recovery = False
        service.tool_markup_retry = True
        cap = 512
        cancel = threading.Event()
        thought_ids = tok.encode(thought, parse_special=True)
        sampling = {"reasoning_budget_tokens": len(thought_ids)} if budget else {}
        injection = REASONING_WRAP_UP if budget else REASONING_CLOSE
        extra = tok.encode(injection, parse_special=True)
        events = list(service.run(ids, True, TOOLS, cap, sampling, cancel))
        done, = [value for kind, value in events if kind == "done"]
        response = openai_collect(openai_chunks(
            service, sampling, ids, True, TOOLS, cap, cancel, run=iter(events),
        ))
        choice = response["choices"][0]
        message = choice["message"]

        first_spent = len(thought_ids) + (0 if budget else 1)
        self.assertEqual(engine.calls, [
            (ids, cap),
            (ids + thought_ids + extra, cap - first_spent - len(extra)),
        ])
        expected_tokens = first_spent + len(extra) + len(tok.encode(continuation)) + 1
        self.assertEqual(done["completion_tokens"], expected_tokens)
        self.assertEqual(response["usage"]["completion_tokens"], expected_tokens)
        with self.subTest(check="channels"):
            self.assertEqual((message["content"] or "").strip(), answer)
            reasoning = "".join(event.text for kind, event in events
                                if kind == "event" and event.kind == "reasoning")
            self.assertEqual(reasoning, thought + injection.split("</think>")[0])
        with self.subTest(check="calls"):
            calls = [(event.call.name, event.call.arguments) for kind, event in events
                     if kind == "event" and event.kind == "tool_call"]
            self.assertEqual(calls, [("record_label", {"label": "blue"})])
            self.assertEqual(len(message["tool_calls"]), 1)
            self.assertEqual(choice["finish_reason"], "tool_calls")
        with self.subTest(check="reasoning token accounting"):
            through_close = injection.split("</think>")[0] + "</think>\n"
            self.assertEqual(done["reasoning_tokens"],
                             len(thought_ids) + len(tok.encode(through_close, parse_special=True)))

    def test_retry_with_backticks(self):
        self.assert_turn("```", budget=False)

    def test_retry_with_tildes(self):
        self.assert_turn("~~~", budget=False)

    def test_budget_with_backticks(self):
        self.assert_turn("```", budget=True)

    def test_budget_with_tildes(self):
        self.assert_turn("~~~", budget=True)
