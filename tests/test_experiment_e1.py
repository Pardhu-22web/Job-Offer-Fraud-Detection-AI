"""
Focused unit and integration tests for Phase 6.2 Experiment E1
(Word-only vs. Combined Word + Character TF-IDF).
"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.utils.validation import check_is_fitted

from src.models.experiment_e1_combined_tfidf import (
    E1_CLASSIFIERS,
    E1_FEATURE_SETS,
    build_e1_pipeline,
    build_e1_vectorizer,
    evaluate_acceptance_criteria,
    get_vectorizer_feature_dims,
    run_e1_experiment,
)


def _make_synthetic_dataset(tmp_dir: Path) -> tuple[Path, Path]:
    """Create a synthetic dataset spanning test fold 0, val fold 1, and train folds 2-6."""
    rows_norm = []
    rows_split = []
    jid = 1

    # Duplicate groups kept strictly inside a single fold.
    for fold, split_name in [
        (0, "test"),
        (1, "validation"),
        (2, "train"),
        (3, "train"),
        (4, "train"),
        (5, "train"),
        (6, "train"),
    ]:
        fold_marker = f"foldmarker{fold}uniq"
        for label in (0, 1):
            for copy_idx in range(3):
                gid = f"G_F{fold}_L{label}"
                if label == 0:
                    text = (
                        f"software engineer python backend team cloud service {fold_marker} "
                        f"analytics design documentation copy{copy_idx}"
                    )
                else:
                    text = (
                        f"urgent cash bonus wire money quick earn remote {fold_marker} "
                        f"instant payment easy work copy{copy_idx}"
                    )
                rows_norm.append(
                    {
                        "job_id": jid,
                        "message_text": text,
                        "normalized_text": text,
                        "label": label,
                        "dup_group_id": gid,
                        "group_has_label_conflict": False,
                    }
                )
                rows_split.append(
                    {
                        "job_id": jid,
                        "dup_group_id": gid,
                        "label": label,
                        "group_has_label_conflict": False,
                        "fold": fold,
                        "split": split_name,
                    }
                )
                jid += 1

    data_path = tmp_dir / "norm.csv"
    splits_path = tmp_dir / "splits.csv"
    pd.DataFrame(rows_norm).to_csv(data_path, index=False)
    pd.DataFrame(rows_split).to_csv(splits_path, index=False)
    return data_path, splits_path


class TestE1FeatureConstruction(unittest.TestCase):
    def test_vectorizers_and_pipelines_unfitted_with_expected_specs(self) -> None:
        w_vec = build_e1_vectorizer("word_only")
        self.assertEqual(w_vec.analyzer, "word")
        self.assertEqual(w_vec.ngram_range, (1, 2))
        self.assertEqual(w_vec.min_df, 3)
        self.assertEqual(w_vec.max_features, 50_000)

        c_vec = build_e1_vectorizer("combined_word_char")
        self.assertIsInstance(c_vec, FeatureUnion)
        parts = dict(c_vec.transformer_list)
        self.assertEqual(set(parts.keys()), {"word", "char"})
        self.assertEqual(parts["word"].analyzer, "word")
        self.assertEqual(parts["word"].ngram_range, (1, 2))
        self.assertEqual(parts["word"].min_df, 3)
        self.assertEqual(parts["char"].analyzer, "char_wb")
        self.assertEqual(parts["char"].ngram_range, (3, 5))
        self.assertEqual(parts["char"].min_df, 5)

        for fs_name, _ in E1_FEATURE_SETS:
            for m_name, _ in E1_CLASSIFIERS:
                pipe = build_e1_pipeline(fs_name, m_name)
                with self.assertRaises(NotFittedError):
                    check_is_fitted(pipe.named_steps["clf"])
                if fs_name == "word_only":
                    with self.assertRaises(NotFittedError):
                        check_is_fitted(pipe.named_steps["tfidf"])
                else:
                    parts_p = dict(pipe.named_steps["tfidf"].transformer_list)
                    with self.assertRaises(NotFittedError):
                        check_is_fitted(parts_p["word"])
                    with self.assertRaises(NotFittedError):
                        check_is_fitted(parts_p["char"])

    def test_rejects_invalid_feature_set_or_classifier(self) -> None:
        with self.assertRaises(ValueError):
            build_e1_vectorizer("invalid_fs")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_e1_pipeline("word_only", "multinomial_nb")

    def test_feature_dims_reported_accurately(self) -> None:
        docs = [
            "alpha beta gamma delta epsilon",
            "alpha beta gamma delta epsilon",
            "alpha beta gamma delta epsilon",
            "alpha beta gamma delta epsilon",
            "alpha beta gamma delta epsilon",
            "zeta theta eta iota kappa",
            "lambda mu nu xi omicron",
        ]
        w_vec = build_e1_vectorizer("word_only").fit(docs)
        w_dims = get_vectorizer_feature_dims(w_vec)
        self.assertEqual(w_dims["char_features"], 0)
        self.assertEqual(w_dims["total_features"], w_dims["word_features"])
        self.assertGreater(w_dims["word_features"], 0)

        c_vec = build_e1_vectorizer("combined_word_char").fit(docs)
        c_dims = get_vectorizer_feature_dims(c_vec)
        self.assertGreater(c_dims["word_features"], 0)
        self.assertGreater(c_dims["char_features"], 0)
        self.assertEqual(c_dims["total_features"], c_dims["word_features"] + c_dims["char_features"])


class TestE1IsolationAndPipelineExecution(unittest.TestCase):
    def test_end_to_end_synthetic_cv_val_isolation_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_path, splits_path = _make_synthetic_dataset(tmp_dir)
            models_dir = tmp_dir / "models"
            json_path = tmp_dir / "e1.json"
            md_path = tmp_dir / "e1.md"
            chart_path = tmp_dir / "e1.png"

            seen_fit_texts: list[str] = []
            orig_build = build_e1_vectorizer

            def _spy_vec(fs_name):
                vec = orig_build(fs_name)
                if isinstance(vec, FeatureUnion):
                    for _, sub in vec.transformer_list:
                        sub.set_params(min_df=1, max_df=1.0)
                else:
                    vec.set_params(min_df=1, max_df=1.0)
                return vec

            from sklearn.feature_extraction.text import TfidfVectorizer
            orig_tf_ft = TfidfVectorizer.fit_transform
            orig_fu_ft = FeatureUnion.fit_transform

            def _wrapped_tf_ft(self, X, y=None):
                seen_fit_texts.extend(str(x) for x in X)
                return orig_tf_ft(self, X, y)

            def _wrapped_fu_ft(self, X, y=None, **fit_params):
                seen_fit_texts.extend(str(x) for x in X)
                return orig_fu_ft(self, X, y, **fit_params)

            with (
                patch("src.models.experiment_e1_combined_tfidf.build_e1_vectorizer", side_effect=_spy_vec),
                patch.object(TfidfVectorizer, "fit_transform", _wrapped_tf_ft),
                patch.object(FeatureUnion, "fit_transform", _wrapped_fu_ft),
            ):
                results = run_e1_experiment(
                    data_path=data_path,
                    splits_path=splits_path,
                    baseline_metrics_path=None,
                    split_summary_path=None,
                    save_outputs=True,
                    models_dir=models_dir,
                    json_path=json_path,
                    md_path=md_path,
                    chart_path=chart_path,
                )

            # Test fold 0 and validation fold 1 must NEVER enter vectorizer.fit_transform.
            self.assertFalse(any("foldmarker0uniq" in t for t in seen_fit_texts))
            self.assertFalse(any("foldmarker1uniq" in t for t in seen_fit_texts))
            self.assertTrue(results["test_fold_0_excluded_from_modeling_and_eval"])
            self.assertEqual(results["train_folds_used"], [2, 3, 4, 5, 6])
            self.assertEqual(results["data_meta"]["locked_test_rows_excluded"], 6)

            # Verify all 4 predetermined configs and separate score types.
            self.assertEqual(len(results["configurations"]), 4)
            self.assertEqual(len(results["paired_comparisons"]), 2)
            by_id = {c["config_id"]: c for c in results["configurations"]}
            self.assertEqual(by_id["word_only__logreg_balanced"]["score_type"], "predict_proba")
            self.assertEqual(by_id["combined_word_char__linear_svc_balanced"]["score_type"], "decision_function")

            # Verify zero vocabulary leakage into fitted fold artifacts (e.g. test/val marker absent).
            comb_pipe = joblib.load(models_dir / "e1_combined_word_char__logreg_balanced.joblib")
            parts = dict(comb_pipe.named_steps["tfidf"].transformer_list)
            self.assertNotIn("foldmarker0uniq", parts["word"].vocabulary_)
            self.assertNotIn("foldmarker1uniq", parts["word"].vocabulary_)
            self.assertFalse(any("ker0" in tok for tok in parts["char"].vocabulary_))
            self.assertFalse(any("ker1" in tok for tok in parts["char"].vocabulary_))

            # Check JSON, Markdown, chart, and model artifacts were written cleanly.
            self.assertTrue(json_path.exists() and md_path.exists() and chart_path.exists())
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["experiment"], "E1_combined_word_char_tfidf")
            self.assertIn("5-Fold Group-Aware CV", md_path.read_text(encoding="utf-8"))
            self.assertIn("Validation Fold `1`", md_path.read_text(encoding="utf-8"))
            for cid in by_id:
                self.assertTrue((models_dir / f"e1_{cid}.joblib").exists())

    def test_acceptance_criteria_helper(self) -> None:
        def _entry(pr_vals, rec_vals, prec_vals, val_pr):
            folds = [
                {
                    "fold": f,
                    "pr_auc": pr,
                    "class_1": {"recall": rec, "precision": prec, "f1": 0.7},
                    "fn": 10,
                    "fp": 2,
                }
                for f, pr, rec, prec in zip([2, 3, 4, 5, 6], pr_vals, rec_vals, prec_vals)
            ]
            return {
                "model_name": "logreg_balanced",
                "display_name": "LogReg (balanced)",
                "train_cv": {
                    "pr_auc": {"mean": float(np.mean(pr_vals)), "std": 0.01},
                    "recall_1": {"mean": float(np.mean(rec_vals)), "std": 0.01},
                    "precision_1": {"mean": float(np.mean(prec_vals)), "std": 0.01},
                    "f1_1": {"mean": 0.7, "std": 0.01},
                    "roc_auc": {"mean": 0.95, "std": 0.01},
                    "oof_metrics": {"fn": 50, "fp": 10},
                },
                "train_cv_folds": folds,
                "validation": {
                    "pr_auc": val_pr,
                    "class_1": {"recall": 0.75, "precision": 0.72, "f1": 0.73},
                    "roc_auc": 0.96,
                    "fn": 25,
                    "fp": 30,
                },
            }

        base = _entry([0.80] * 5, [0.70] * 5, [0.75] * 5, 0.81)
        better = _entry([0.82, 0.83, 0.82, 0.81, 0.82], [0.72] * 5, [0.74] * 5, 0.82)
        res_pass = evaluate_acceptance_criteria(base, better)
        self.assertTrue(res_pass["checks"]["meets_acceptance_criteria"])
        self.assertTrue(res_pass["checks"]["cv_pr_auc_gain_ge_0_015"])

        worse_val = _entry([0.82] * 5, [0.72] * 5, [0.74] * 5, 0.80)
        res_fail = evaluate_acceptance_criteria(base, worse_val)
        self.assertFalse(res_fail["checks"]["meets_acceptance_criteria"])
        self.assertFalse(res_fail["checks"]["validation_pr_auc_not_worse"])


if __name__ == "__main__":
    unittest.main()
