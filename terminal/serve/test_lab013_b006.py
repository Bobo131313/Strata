"""STR-B006: pending reasoning calls and the opt-in close retry."""
import threading
import unittest

from serve.server import REASONING_CLOSE, Service, openai_chunks, openai_collect
from serve.test_reasoning_loop_recovery import RecordingEngine, Tokenizer


CAP = 512
THOUGHT = "Checking the label.\n"
CALL = (
    "<tool_call>\n<function=record_label>\n"
    "<parameter=label>blue</parameter>\n</function>\n</tool_call>"
)
TOOLS = [{
    "name": "record_label",
    "parameters": {
        "type": "object",
        "properties": {"label": {"type": "string"}},
        "required": ["label"],
    },
}]
CONTINUATION = "Continuation sentinel."


class CloseRetryOrdering(unittest.TestCase):
    def assert_turn(self, first, *, retry, continued=False, call=False, reasoning=THOUGHT):
        tok = Tokenizer()
        ids = tok.encode("<|im_start|>assistant\n<think>\n", parse_special=True)
        engine = RecordingEngine(tok, [first, CONTINUATION])
        service = Service(engine, tok, None)
        service.answer_room = False
        service.reasoning_close_retry = retry
        service.reasoning_loop_recovery = False
        service.tool_markup_retry = True
        # Only the schema is declared. Direct generation has no tool dispatcher.
        self.assertIsNone(service.mcp)
        cancel = threading.Event()
        events = list(service.run(ids, True, TOOLS, CAP, {}, cancel))
        output = [event for kind, event in events if kind == "event"]
        done, = [value for kind, value in events if kind == "done"]
        response = openai_collect(openai_chunks(
            service, {}, ids, True, TOOLS, CAP, cancel, run=iter(events),
        ))
        choice = response["choices"][0]

        first_ids = tok.encode(first, parse_special=True)
        close_ids = tok.encode(REASONING_CLOSE, parse_special=True)
        # Each pass counts its EOS against the cap, including the first pass of a retry.
        spent = len(first_ids) + 1
        expected_passes = [(ids, CAP)]
        if continued:
            spent += len(close_ids)
            expected_passes.append((ids + first_ids + close_ids, CAP - spent))
            spent += len(tok.encode(CONTINUATION)) + 1

        calls = [(event.call.name, event.call.arguments)
                 for event in output if event.kind == "tool_call"]
        with self.subTest(check="tool events"):
            self.assertEqual(calls, [("record_label", {"label": "blue"})] if call else [])
        with self.subTest(check="generation passes"):
            self.assertEqual([cap for _, cap in engine.calls],
                             [cap for _, cap in expected_passes])
            self.assertEqual(engine.calls, expected_passes)
        with self.subTest(check="finish reasons"):
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(choice["finish_reason"], "tool_calls" if call else "stop")
        with self.subTest(check="remaining completion cap"):
            self.assertEqual(CAP - done["completion_tokens"], CAP - spent)
        with self.subTest(check="output"):
            self.assertEqual("".join(e.text for e in output if e.kind == "reasoning"),
                             reasoning)
            self.assertEqual("".join(e.text for e in output if e.kind == "content"),
                             CONTINUATION if continued else "")
        self.assertTrue(all(kind in {"event", "done", "ping"} for kind, _ in events))

    def test_b006_t01_pending_call_retry_disabled(self):
        self.assert_turn(THOUGHT + CALL, retry=False, call=True)

    def test_b006_t02_pending_call_retry_enabled(self):
        self.assert_turn(THOUGHT + CALL, retry=True, call=True)

    def test_b006_t03_call_after_reasoning_closure(self):
        self.assert_turn(THOUGHT + "</think>\n\n" + CALL, retry=True, call=True)

    def test_b006_t04_reasoning_only_allows_one_continuation(self):
        self.assert_turn(THOUGHT, retry=True, continued=True,
                         reasoning=THOUGHT + "\n")

    def test_b006_t05_invalid_markup_is_reasoning(self):
        # An EOF inside a call stays in rcall, outside the close-retry gate.
        incomplete = CALL.split("</parameter>")[0]
        with self.subTest(markup="incomplete"):
            self.assert_turn(THOUGHT + incomplete, retry=True,
                             reasoning=THOUGHT + incomplete)
        # A closed block with an undeclared name is prose and leaves the retry eligible.
        undeclared = CALL.replace("record_label", "unknown_label")
        with self.subTest(markup="undeclared"):
            self.assert_turn(THOUGHT + undeclared, retry=True, continued=True,
                             reasoning=THOUGHT + undeclared + "\n")
