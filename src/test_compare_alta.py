"""Tests for paired analysis of private per-study ranks."""

import json
import tempfile
import unittest
from pathlib import Path

from src.compare_alta import compare_rank_files
from src.provenance import directory_sha256, file_sha256, files_sha256


class CompareALTATests(unittest.TestCase):
    def test_matched_seed_comparison_and_missing_query(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            references, candidates = [], []
            for seed in (42, 123, 456):
                queries = [
                    {"patient_id": "p1", "study_id": "s1", "i2t_rank": 1, "t2i_rank": 1},
                    {"patient_id": "p2", "study_id": "s2", "i2t_rank": 1, "t2i_rank": 1},
                ]
                for strategy, paths in (("alta", references), ("visual_lora", candidates)):
                    path = root / f"{strategy}-{seed}.json"
                    path.write_text(json.dumps({
                        "seed": seed, "strategy": strategy, "split": "test", "queries": queries,
                        "rank": 0 if strategy == "alta" else 8,
                        "provenance": {
                            "mrm_sha256": "m", "cxrbert_sha256": "b",
                            "image_index_sha256": "i", "split_sha256": {"test": "t"},
                            "training_code_sha256": "c",
                        },
                        "evaluation_code_sha256": "e",
                        "training_protocol": {"batch_size": 2},
                    }), encoding="utf-8")
                    paths.append(path)
            result = compare_rank_files(references, candidates, margin_pp=3, repetitions=1000)
            self.assertTrue(result["noninferior"])
            self.assertEqual(result["bootstrap"]["difference_pp"], 0.0)
            for path in references + candidates:
                data = json.loads(path.read_text(encoding="utf-8"))
                data["split"] = "valid"
                path.write_text(json.dumps(data), encoding="utf-8")
            validation = compare_rank_files(references, candidates, margin_pp=3, repetitions=1000)
            self.assertIsNone(validation["noninferior"])
            altered = json.loads(candidates[-1].read_text(encoding="utf-8"))
            altered["provenance"]["mrm_sha256"] = "different"
            candidates[-1].write_text(json.dumps(altered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "share input provenance"):
                compare_rank_files(references, candidates, margin_pp=3, repetitions=1000)
            altered["provenance"]["mrm_sha256"] = "m"
            altered["queries"].pop()
            candidates[-1].write_text(json.dumps(altered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same patient-study"):
                compare_rank_files(references, candidates, margin_pp=3, repetitions=1000)

    def test_allow_strategy_lr_flag_and_per_seed_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            references, candidates = [], []
            for seed in (42, 123, 456):
                queries = [
                    {"patient_id": "p1", "study_id": "s1", "i2t_rank": 1, "t2i_rank": 1},
                    {"patient_id": "p2", "study_id": "s2", "i2t_rank": 2, "t2i_rank": 2},
                ]
                for strategy, lr, scope, paths in (
                    ("alta", 5.625e-5, "attn", references),
                    ("visual_lora", 3.0e-4, "attn_mlp", candidates),
                ):
                    path = root / f"{strategy}-{seed}.json"
                    path.write_text(json.dumps({
                        "seed": seed, "strategy": strategy, "split": "test", "queries": queries,
                        "rank": 0 if strategy == "alta" else 8,
                        "lora_scope": scope,
                        "provenance": {
                            "mrm_sha256": "m", "cxrbert_sha256": "b",
                            "image_index_sha256": "i", "split_sha256": {"test": "t"},
                            "training_code_sha256": "c",
                        },
                        "evaluation_code_sha256": "e",
                        "training_protocol": {"batch_size": 16, "lr": lr, "epochs": 30},
                    }), encoding="utf-8")
                    paths.append(path)
            with self.assertRaisesRegex(ValueError, "training protocol"):
                compare_rank_files(references, candidates, margin_pp=3, repetitions=1000)
            result = compare_rank_files(
                references, candidates, margin_pp=3, repetitions=1000, allow_strategy_lr=True
            )
            self.assertEqual(result["candidate_lora_scope"], "attn_mlp")
            self.assertEqual(set(result["per_seed"]), {"42", "123", "456"})

    def test_input_fingerprints_change_with_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            item = root / "weights.bin"
            item.write_bytes(b"first")
            before = (file_sha256(item), directory_sha256(root), files_sha256(root, ["weights.bin"]))
            item.write_bytes(b"second")
            after = (file_sha256(item), directory_sha256(root), files_sha256(root, ["weights.bin"]))
            self.assertTrue(all(left != right for left, right in zip(before, after)))


if __name__ == "__main__":
    unittest.main()
