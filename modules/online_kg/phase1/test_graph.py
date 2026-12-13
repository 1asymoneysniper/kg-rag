import unittest

from .clean import Decision, apply
from .graph import assemble, can_link, same_statement


class GraphTests(unittest.TestCase):
    def test_separate_sentences_do_not_form_a_flow(self):
        row = dict(text="物料进入甲塔。乙塔启动。", entities=[["MAT", "物料", 0, 2], ["EQU", "乙塔", 7, 9]])
        self.assertFalse(same_statement(row, [0, "输入", 1]))

    def test_same_equipment_and_tag_keep_all_sources(self):
        rows = []
        for i, tag in enumerate(["V-201", "V-201", "V-202"]):
            rows.append(dict(text="分离器 " + tag, source=dict(document_id="d", record_key=str(i), chunk_id=str(i)),
                             entities=[["EQU", "分离器", 0, 3], ["EQUN", tag, 4, 9]],
                             verified=[[0, "对应", 1]]))
        graph = assemble(rows, "s", "b", "cleaned")
        self.assertEqual(len(graph["nodes"]), 4)
        self.assertEqual([len(e["evidence"]) for e in graph["edges"]], [2, 1])

    def test_invalid_edits_and_source_spans(self):
        row = dict(text="分离器 V-201", source=dict(document_id="d", record_key="r", chunk_id="c"),
                   entities=[["EQU", "分离器", 0, 3], ["EQUN", "V-201", 4, 9]],
                   triples=[[0, "对应", 1]])
        apply([row], Decision(drop=[], aliases=[], keep=[(0, 0), (0, -1), (20, 0)], fix=[]))
        graph = assemble([row], "session", "batch", "cleaned")
        self.assertEqual(graph["edges"][0]["evidence"], [["c", 0, 3, 4, 9]])
        self.assertNotEqual(graph["nodes"][0]["id"],
                            assemble([row], "other", "batch", "cleaned")["nodes"][0]["id"])
        apply([row], Decision(drop=[], aliases=[], keep=[], fix=[(0, 0, 1, "对应", 0)]))
        self.assertEqual(row["verified"], [])
        row["entities"][1][1] = "V-2"
        with self.assertRaises(ValueError):
            assemble([row], "session", "batch", "cleaned")

    def test_distinct_operating_conditions(self):
        source = dict(document_id="d", record_key="r")
        for left, right in [("热低分油", "冷低分油"), ("贫胺液", "富胺液"), ("V-102", "V-103")]:
            self.assertFalse(can_link(["MAT", left], ["MAT", right], source, source, {}))
