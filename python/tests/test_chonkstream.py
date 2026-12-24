"""Tests against the mock server:   python -m unittest discover -s tests   (in the python folder; no model, no network)"""
import datetime
import json
import os
import sys
import tempfile
import typing
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import mock_server  # noqa: E402
from chonkstream import ChonkStreamError, Client, Recording, tool_schema  # noqa: E402
from chonkstream import internals as internals_module  # noqa: E402


def add(a: int, b: int = 1, how: typing.Literal["fast", "slow"] = "fast", note: typing.Optional[str] = None) -> int:
    """Adds two numbers."""
    return a + b


class Tests(unittest.TestCase):
    def setUp(self):
        self.srv = mock_server.start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = tmp.name
        self.port = self.srv.server_address[1]
        self.write_token("t1")
        self.c = Client("http://127.0.0.1:%d/v1" % self.port, data_dir=self.data, api_key="k")

    def write_token(self, t):
        os.makedirs(os.path.join(self.data, "run"), exist_ok=True)
        with open(os.path.join(self.data, "run", "server-%d.json" % self.port), "w") as f:
            json.dump({"token": t}, f)

    def test_chat_and_stream(self):
        a = self.c.chat("hello", seed=5)
        self.assertEqual((a.text, a.reasoning, a.finish_reason, a.usage["total_tokens"], a.internals), ("Caf\u00e9 hello", "hm", "stop", 5, None))
        self.assertEqual(self.srv.seen[-1][2], {"seed": 5, "messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(self.srv.seen[-1][3]["Authorization"], "Bearer k")
        self.assertNotIn("X-NC-Token", self.srv.seen[-1][3])          # /v1/ does not need it, so it is not sent
        with self.c.stream([{"role": "user", "content": "hello"}], progress=True) as s:
            types = [e.type for e in s]
        self.assertEqual(types, ["progress", "reasoning", "content", "content", "done"])
        self.assertEqual((s.answer.text, s.answer.usage["total_tokens"], s.answer.recipe), (a.text, 5, {"seed": 1}))
        self.assertEqual(s.answer.message, {"role": "assistant", "content": a.text, "reasoning_content": "hm"})

    def test_errors(self):
        with self.assertRaises(ChonkStreamError) as e:
            self.c.chat("fail")
        self.assertEqual((e.exception.status, e.exception.code), (400, "context_length_exceeded"))
        with self.assertRaises(ChonkStreamError) as e:
            self.c.stream("break").result()
        self.assertEqual(e.exception.code, "device_lost")
        for bad in ("https://x", "http://u:p@127.0.0.1", "127.0.0.1:80", "http://127.0.0.1/x"):
            self.assertRaises(ValueError, Client, bad)
        self.assertRaises(ChonkStreamError, Client("http://192.0.2.1", data_dir=self.data).sessions)       # nothing is sent there
        self.assertRaises(ChonkStreamError, Client("http://127.0.0.1:%d" % self.port).sessions)

    def test_tools(self):
        p = tool_schema(add)["function"]["parameters"]
        self.assertEqual(p["required"], ["a"])
        self.assertEqual([p["properties"][k]["type"] for k in "ab"] + [p["properties"]["how"]["enum"], p["properties"]["note"]["type"]],
                         ["integer", "integer", ["fast", "slow"], "string"])
        calls = [e.tool_call for e in self.c.stream("go", tools=[add]) if e.type == "tool_call"]
        self.assertEqual([c.name for c in calls], ["add", "add", "nope"])
        self.assertEqual(calls[0].parsed(), {"a": 2, "b": 3})
        a, msgs = self.c.run_tools("go", [add])
        self.assertEqual(a.text, "5|Error: argument 'a' must be of type integer|Error: there is no tool named nope")
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool", "tool", "tool", "assistant"])
        a, _ = self.c.run_tools("go", [add], approve=lambda call: False)
        self.assertIn("refused", a.text)

    def test_tools_failure_keeps_the_conversation(self):
        def roles(e):
            return [m["role"] for m in e.exception.messages]
        given = [{"role": "user", "content": "go"}]
        with self.assertRaises(ChonkStreamError) as e:              # no final answer after the last round
            self.c.run_tools(given, [add], max_rounds=1)
        self.assertEqual((roles(e), len(given)), (["user", "assistant", "tool", "tool", "tool"], 1))
        self.assertEqual(e.exception.messages[2], {"role": "tool", "tool_call_id": "call_1", "content": "5"})
        a, _ = self.c.run_tools(e.exception.messages, [add])        # and it goes on from there
        self.assertTrue(a.text.startswith("5|"))

        def broken(a: int, b: int) -> int:
            raise OSError("disk")
        broken.__name__ = "add"
        with self.assertRaises(OSError) as e:                       # an exception of a tool: every call has a result
            self.c.run_tools("go", [broken])
        self.assertEqual([m.get("tool_call_id") for m in e.exception.messages[2:]], ["call_1", "call_2", "call_3"])

        def stop():
            self.srv.shutdown()
            self.srv.server_close()
            return True
        with self.assertRaises(ChonkStreamError) as e:              # the server goes away during the loop
            self.c.run_tools("go", [add], approve=lambda call: call.id != "call_1" or stop())
        self.assertEqual(roles(e), ["user", "assistant", "tool", "tool", "tool"])
        with self.assertRaises(ChonkStreamError) as e:
            self.c.chat("x")
        self.assertIsNone(e.exception.messages)

    def test_tool_results_and_exceptions(self):
        def when(a: int, b: int) -> dict:
            ran.append(a)
            return {"when": datetime.date(2026, 1, 2), "path": {"x"}}
        when.__name__ = "add"
        ran: list = []
        a, _ = self.c.run_tools("go", [when])                       # a result that JSON does not know is still a result
        self.assertTrue(a.text.startswith('{"when": "2026-01-02"'), a.text)
        self.assertEqual(ran, [2])

        def mistake(a: int, b: int) -> int:
            raise ValueError("a bug of the function")
        mistake.__name__ = "add"
        with self.assertRaisesRegex(ValueError, "a bug of the function") as e:
            self.c.run_tools("go", [mistake])
        self.assertEqual(len(e.exception.messages), 5)

    def test_cut_call_has_a_result(self):
        a, msgs = self.c.run_tools("cut", [add])
        self.assertEqual((a.finish_reason, [m["role"] for m in msgs]), ("length", ["user", "assistant", "tool", "tool", "tool"]))
        self.assertIn("not run", msgs[-1]["content"])

    def test_error_text_and_lost_connection(self):
        self.assertEqual(str(ChonkStreamError("too large", 413, 413)), "too large (413, 413)")      # an older server sent numbers
        with self.assertRaises(ChonkStreamError) as e:              # the server ends in the middle of the stream
            self.c.stream("hang up").result()
        self.assertEqual(e.exception.status, 0)
        with self.assertRaises(ChonkStreamError):                   # ... and of a JSON answer
            self.c.chat("hang up")

    def test_tokens_and_sessions(self):
        self.assertEqual(self.c.detokenize(self.c.tokenize("ab")), "ab")
        self.assertEqual(self.c.count_tokens("x")["count"], 5)
        self.c.save_session("a", messages=[{"role": "system", "content": "doc"}])
        with self.assertRaises(ChonkStreamError) as e:
            self.c.save_session("a")
        self.assertEqual(e.exception.code, "name_taken")
        self.srv.token = "t2"                                       # the server was started again
        self.write_token("t2")
        self.assertEqual(self.c.sessions()["data"], [{"name": "a"}])
        self.assertEqual(self.c.load_session("a")["tokens"], 7)
        self.c.delete_session("a")
        self.assertRaises(ChonkStreamError, self.c.session, "a")

    def check_recording(self, r):
        self.assertEqual((len(r), r.token_ids, r.positions), (2, [7, 8], [3, 9]))
        self.assertEqual(r[1].expert_ids.tolist(), [[1, 2, 3], [4, 5, 7]])
        self.assertEqual(r[0].expert_weights.tolist(), [[1, .5, .25]] * 2)
        self.assertEqual(r[0].expert_ids[1, 2], 6)
        self.assertTrue(r[0].dense and r[0].attended is None and not r[1].dense)
        self.assertEqual(r[-1].attended.tolist(), [[0, 5, 6, 9]])
        self.assertEqual((r[1].hidden.tolist(), r[1].top_ids.tolist(), r[1].top_logits.tolist()), ([.5, -1], [7, 2], [3.5, 3.25]))
        self.assertEqual(r.expert_counts()[(1, 2)], 2)
        self.assertAlmostEqual(r.tier_shares()["ssd"], 1 / 6)

    def test_internals(self):
        a = self.c.chat("x", internals=["experts", "attention", "hidden", "top_logits"])
        self.assertEqual(self.srv.seen[-1][2]["internals"], {"experts": True, "attention": True, "hidden": True, "top_logits": 20})
        self.check_recording(a.internals)
        self.assertEqual(a.internals.summary, {"records": 2})
        path = os.path.join(self.data, "r.nci")
        a.internals.save(path)
        self.check_recording(Recording.open(path))
        a = self.c.chat("x", internals={"experts": True, "output": "file"})
        self.assertIsNone(a.internals)
        self.check_recording(self.c.download_internals(a.id))
        self.c.download_internals(a.id, path)
        with open(path, "rb") as f:
            data = f.read()
        self.assertEqual(data, mock_server.nci())
        self.assertEqual(len(Recording.from_bytes(data[:-1])), 1)       # an incomplete last record
        self.assertRaises(ValueError, Recording.from_bytes, b"x" * 40)
        with mock.patch.object(internals_module, "_np", None):
            r = Recording.from_bytes(data)
            self.check_recording(r)
            self.assertRaises(ImportError, lambda: r.expert_ids)
        if internals_module._np is not None:
            r = Recording.from_bytes(data)
            self.assertEqual((r.expert_ids.shape, r.expert_ids.dtype.name, r.hidden.shape), ((2, 2, 3), "uint16", (2, 2)))


if __name__ == "__main__":
    unittest.main()
