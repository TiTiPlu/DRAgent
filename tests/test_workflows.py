"""Offline contract checks. No patient records, credentials or model calls."""

import csv
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from agents.comparators import direct, single_rag
from evaluation import loader, scoring


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        keys = ("LLM_API_KEY DISTILL_API_KEY DIFY_STYLE_TRANSFER_KEY DIFY_OPHTHALMOLOGIST_KEY "
                "DIFY_LASER_SURGEON_KEY DIFY_ENDOCRINOLOGIST_KEY DIFY_PHARMACIST_KEY DIFY_NURSE_KEY")
        with patch.dict(os.environ, dict.fromkeys(keys.split(), "test")), \
             patch.dict(sys.modules, {"requests": Mock(), "pandas": Mock()}):
            from agents import pipeline
        cls.pipeline = pipeline

    def test_eye_findings_markdown_and_inline_fields(self):
        for section in (
            "- [ ] **视盘**：甲\n* **黄斑**: 乙\n- **视网膜**丙",
            "- 视盘：甲 - 黄斑区:乙 - 视网膜：丙",
            r"* **\*\*视盘\*\***：甲" + "\n黄斑：乙\n视网膜：丙",
        ):
            with self.subTest(section=section):
                record = f"## 5. 眼部检查\n{section}\n## 6. 诊断"
                self.assertEqual(self.pipeline.extract_eye_exam_sections(record), ("甲", "乙", "丙"))

    def test_eye_writeback_only_updates_matched_values(self):
        record = ("视盘：甲\r\n## 5. 眼部检查\r\n视盘：甲\r\n  - **黄斑**：  \r\n"
                  "  - **视网膜**：\r\n    - 乙\r\n    - 丙\r\n## 6. 诊断\r\n视盘：甲")
        expected = ("视盘：甲\r\n## 5. 眼部检查\r\n视盘：新描述\r\n  - **黄斑**：  \r\n"
                    "  - **视网膜**：\r\n    - 丁\r\n    - 戊\r\n## 6. 诊断\r\n视盘：甲")
        replies = {"视盘：甲": "视盘：新描述", "视网膜：- 乙\r\n    - 丙": "视网膜：- 丁\r\n    - 戊"}
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(self.pipeline, "call_style_transfer", side_effect=replies.__getitem__):
            path = Path(folder) / "record.md"
            path.write_bytes(record.encode())
            self.assertTrue(self.pipeline.apply_style_transfer(str(path)))
            self.assertEqual(path.read_bytes(), expected.encode())

    def test_report_request(self):
        p = self.pipeline
        with patch.object(p.ReportGenerator, "_load_ffa_json", return_value={"17_right": "caption"}), \
             patch.object(p.ReportGenerator, "encode_image", return_value="aW1n"), \
             patch.object(p.requests, "post") as post, patch.object(p.time, "sleep"):
            gen = p.ReportGenerator()
            gen.model, gen.cohort = "gpt-5", "hybrid"
            post.return_value.json.return_value = {"choices": [{"message": {"content": "record"}}]}
            self.assertEqual(gen.generate_report("17_right.jpg", "DR1"), "record")
            payload = post.call_args.kwargs["json"]
            self.assertNotIn("temperature", payload)
            self.assertNotIn("max_tokens", payload)
            self.assertEqual(payload.get("max_completion_tokens"), 10000)

    def test_chat_requires_message_end(self):
        def parse(*events):
            lines = ['data: {"event":"message","answer":"text","conversation_id":"id"}', *events]
            return self.pipeline._parse_sse(Mock(iter_lines=lambda: iter(lines)))

        end = 'data: {"event":"message_end"}'
        self.assertEqual(parse(end), ("text", "id"))
        for events in [(), ('data: [DONE]',), ('data: {"event":"error"}', end),
                       ('data: {"event":"workflow_finished","data":{"status":"failed"}}', end),
                       ('data: {', end)]:
            with self.subTest(events=events):
                self.assertEqual(parse(*events), (None, None))

    def test_pipeline(self):
        pipeline = self.pipeline
        captions = {"117_right.jpg": "other eye", "17_right.jpg": "correct eye"}
        self.assertEqual(pipeline.ReportGenerator._get_ffa_caption("17_right.jpg", captions), "correct eye")
        specialist = Mock(return_value=("否，需要修改", None))
        with patch.object(pipeline, "ask_ophthalmologist", side_effect=[("first", None), ("second", None),
                                                                      ("third", None)]) as eye:
            args = ("id", {"report": "record"}, "initial", "question", "review")
            self.assertEqual(pipeline.expert_discussion(specialist, *args), ("third", True))
            self.assertEqual(eye.call_count, 3)
            self.assertEqual(pipeline.expert_discussion(Mock(return_value=("是", None)), *args),
                             ("initial", True))

    def test_metric_errors_are_not_scores(self):
        deps = {k: Mock() for k in ("jieba", "pandas", "bert_score", "rouge_chinese",
                                    "nltk.translate.bleu_score", "nltk.translate.meteor_score")}
        with patch.dict(sys.modules, loader=loader, **deps):
            from evaluation import objective_metrics as metrics
        with patch.object(metrics, "tokenize", side_effect=LookupError("missing resource")):
            for score in (metrics.meteor, metrics.rouge_l):
                with self.subTest(metric=score.__name__), self.assertRaises(LookupError):
                    score("plan", "reference")
        with patch.object(metrics, "tokenize", str), \
             patch.object(metrics, "sentence_bleu", side_effect=ValueError("invalid input")):
            with self.assertRaises(ValueError):
                metrics.bleu_scores("plan", "reference")

    def test_manifest(self):
        def read(name):
            with (scoring.BASE.parent / name).open(encoding="utf-8-sig", newline="") as f:
                return list(csv.DictReader(f))

        split = read("evaluation_split_588.csv")
        manifest = read("Supplementary_Data_1_drafting_model_manifest.csv")
        cases = {row["Case ID"]: row["DR grade"] for row in manifest}
        self.assertEqual((len(split), len(manifest), len(cases)), (588, 588, 588))
        self.assertEqual(cases, {r["case_id"]: r["dr_grade"].replace("-", "") for r in split})
        self.assertEqual(Counter(r.get("blinded_review") for r in split), {"1": 187, "0": 401})
        self.assertEqual(Counter(r["Drafting model"] for r in manifest),
                         dict.fromkeys(["GPT-5", "Gemini 2.5 Flash", "DeepSeek-V3.1", "Qwen3.5-flash"], 147))

    def test_rubrics(self):
        self.assertEqual([len(scoring.ITEMS[s]) for s in ("ophthalmic", "endocrine")], [24, 14])
        self.assertTrue(all(scoring.prompt(i) for i in range(1, 17)))
        self.assertEqual(len(scoring.ALL), 43)
        self.assertEqual((len(scoring.DECISIONS), len(scoring.OMISSIONS)), (29, 14))
        self.assertEqual(scoring.DECISIONS & scoring.OMISSIONS, {"B8"})
        self.assertEqual(set(scoring.ALL) - scoring.DECISIONS - scoring.OMISSIONS, {"B3"})

    def test_eye_freeze(self):
        for laser in ("PRP", "OTHER", "NONE"):
            ask = Mock(side_effect=["RESULT: C7", f"RESULT LASER:{laser};VEGF:YES;CATARACT:YES"])
            lock = scoring.freeze("ophthalmic", "DR-4", "record", ask)
            self.assertIn("DR4", ask.call_args.args[1])
            self.assertIn("record", ask.call_args.args[1])
            w = lock["weights"]
            self.assertTrue({"C1", "C7", "D2"} <= w.keys())
            self.assertNotIn("D1", w)
            self.assertEqual("P8" in w, laser == "PRP")
            self.assertEqual("P1" in w, laser != "NONE")
            for verdict, pct in [("TRUE", 100), ("FALSE", 0)]:
                out = "Scoring results\n" + "\n".join(f"{k}: {verdict}" for k in w)
                result = scoring.score_ncr(lock, "record", "draft", Mock(return_value=out))
                self.assertEqual(result["ncr_percent"], pct)
                self.assertEqual(result["denominator"], lock["denominator"])
            for invalid in ["S1: TRUE", "S1: TRUE\nS1: FALSE", out + "\nC4: TRUE"]:
                with self.assertRaises(ValueError):
                    scoring.score_ncr(lock, "record", "draft", Mock(return_value=invalid))
            with self.assertRaises(ValueError):
                scoring.score_ncr(lock, "another record", "draft", Mock(return_value=out))

    def test_endocrine(self):
        flags = {k: {"verdict": k == "X2", "quote": "record" if k == "X2" else ""}
                 for k in scoring.ids("X", 10)}
        lock = scoring.freeze("endocrine", "DR1", "record", Mock(return_value=json.dumps(flags)))
        self.assertEqual(lock["denominator"], 7)
        rows = {k: {"verdict": k == "X2", "quote": "plan" if k == "X2" else ""} for k in lock["weights"]}
        out = scoring.score_ncr(lock, "record", "plan", Mock(return_value=json.dumps(rows)))
        self.assertAlmostEqual(out["ncr_percent"], 300 / 7)
        rows["X2"]["quote"] = "invented"
        with self.assertRaises(ValueError):
            scoring.score_ncr(lock, "record", "plan", Mock(return_value=json.dumps(rows)))

    def test_nncr(self):
        for key, decision, omission in [("B3", False, False), ("B8", True, True),
                                         ("D7", False, True), ("A2", True, False)]:
            replies = []
            for group, order in scoring.GROUPS.items():
                bits = "".join("1" if k == key else "0" for k in order)
                row = {"case_quote": "record", "plan_quote": "plan", "why": "example"}
                if key in ("D7", "A2"):
                    row["subitems"] = ["points"]
                replies.append(json.dumps({"groups": {group: bits},
                                           "positives": {key: row} if key in order else {}}))
            result = scoring.score_nncr("record", "plan", Mock(side_effect=replies))
            self.assertEqual(result["hit_count"], 1)
            self.assertEqual((result["decision_error"], result["omission"]), (decision, omission))
        with self.assertRaises(ValueError):
            scoring.score_nncr("record", "plan", Mock(return_value='{"groups":{"A":"01000"},"positives":{}}'))

    def test_comparators(self):
        self.assertEqual(direct("record", "DR1", Mock(return_value="plan")), "plan")
        for feedback, rounds, converged in [(["No: edit", "Yes: done"], 2, True), (["No: edit"] * 9, 9, False)]:
            stages = ["initial plan"]
            for f in feedback:
                stages.append(f)
                if f.startswith("No"):
                    stages.append("new plan")
            complete = Mock(side_effect=[t for s in stages for t in ("query", "guideline", s)])
            result = single_rag("record", "DR1", complete, lambda query: "source")
            self.assertEqual(result["plan"], "new plan")
            self.assertEqual(len(result["reviews"]), rounds)
            self.assertEqual(result["converged"], converged)
            self.assertIn("No: edit", complete.call_args_list[8].args[1])
            self.assertFalse(any("{{" in c.args[1] for c in complete.call_args_list))


if __name__ == "__main__":
    unittest.main()
