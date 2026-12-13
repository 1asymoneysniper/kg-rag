import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from .answer import answer, generate, markdown_context, valid


def reply(text, reason="stop"):
    yield SimpleNamespace(content=text, response_metadata={"finish_reason": reason})


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.db = Mock()
        self.nodes = [dict(id=k, name="同名设备", kind="EQU") for k in "abc"]
        self.chunks = [dict(id=k, text=text, source='{"source_file":"规程"}')
                       for k, text in [("x", "正常运行时甲到乙"), ("y", "停车时乙到丙")]]
        self.result = dict(seed_ids=["a"], subgraph=[
            dict(head_id=a, tail_id=b, via=a, neighbor=b, relation="导致", hop=i, proof=[c, 3, 4, 5, 6])
            for i, a, b, c in [(1, "a", "b", "x"), (2, "b", "c", "y")]])
        self.db.run.side_effect = [self.nodes, self.chunks]

    def test_different_conditions(self):
        context, refs = markdown_context(self.db, "s", self.result, 5000)
        self.assertIn("E2 → 导致 → E3", context)
        self.assertFalse(valid("所以甲导致丙 [R1][R2]", refs))
        self.assertTrue(valid("正常运行时甲到乙 [R1]\n停车时乙到丙 [R2]", refs))

    def test_budget_keeps_complete_edges(self):
        context, refs = markdown_context(self.db, "s", self.result, 10)
        self.assertEqual((context, refs), ("", {}))

    def test_invalid_citation_falls_back(self):
        model = Mock()
        model.stream.return_value = reply("无依据 [R99]")
        with patch(__package__ + ".answer.search", return_value=self.result):
            out = answer(self.db, "s", "问题", model_factory=lambda: model)
        self.assertEqual(out["status"], "invalid_citations")
        self.assertNotIn("R99", out["answer"])
        self.assertEqual(out["references"]["R2"]["proof"][0], "y")

    def test_no_hit_skips_generation(self):
        factory = Mock()
        with patch(__package__ + ".answer.search", return_value={"subgraph": []}):
            out = answer(self.db, "s", "V-99999", model_factory=factory)
        self.assertEqual(out["status"], "insufficient")
        factory.assert_not_called()

    def test_cross_condition_chain_falls_back(self):
        model = Mock()
        model.stream.return_value = reply("甲必然导致丙 [R1][R2]")
        with patch(__package__ + ".answer.search", return_value=self.result):
            out = answer(self.db, "s", "甲会导致丙吗？", model_factory=lambda: model)
        self.assertEqual(out["status"], "invalid_citations")
        self.assertNotIn("必然", out["answer"])
        self.assertIn("正常运行", out["references"]["R1"]["excerpt"])
        self.assertIn("停车", out["references"]["R2"]["excerpt"])

    def test_timeout_discards_partial_answer(self):
        def interrupted():
            yield SimpleNamespace(content="未完成", response_metadata={})
            raise TimeoutError()
        model = Mock()
        model.stream.side_effect = [interrupted(), reply("结论 [R1]")]
        self.assertEqual(generate(model, []), "结论 [R1]")
        self.assertEqual(model.stream.call_count, 2)

    def test_truncation_cannot_publish_partial_answer(self):
        model = Mock()
        model.stream.return_value = reply("结论 [R1]", "length")
        with self.assertRaises(ValueError):
            generate(model, [])
        self.assertEqual(model.stream.call_count, 1)

    def test_persistent_timeout_returns_evidence(self):
        model = Mock()
        model.stream.side_effect = TimeoutError()
        with patch(__package__ + ".answer.search", return_value=self.result):
            out = answer(self.db, "s", "问题", model_factory=lambda: model)
        self.assertEqual(out["status"], "model_timeout")
        self.assertEqual(model.stream.call_count, 2)
        self.assertIn("R2", out["references"])
