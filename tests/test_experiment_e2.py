"""
Focused unit and integration tests for Phase 6.2 Experiment E2
(Controlled Hyperparameter Tuning on Word-Only TF-IDF).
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted

from src.models.experiment_e2_hyperparameter_tuning import (
    build_e2_classifier,
    build_e2_grid,
    build_e2_pipeline,
    compute_vs_baseline_comparison,
    run_e2_experiment,
    select_e2_recommendations,
)


def _make_synthetic_dataset(tmp_dir: Path) -> tuple[Path, Path]:
    rows_norm = []
    rows_split = []
    jid = 1
    for fold, split_name in [
        (0, "test"),
        (1, "validation"),
        (2, "train"),
        (3, "train"),
        (4, "train"),
        (5, "train"),
        (6, "train"),
    ]:
        marker = f"e2foldmark{fold}z"
        for label in (0, 1):
            for copy_idx in range(3):
                gid = f"G_F{fold}_L{label}"
                if label == 0:
                    text = f"software engineer python backend cloud api {marker} copy{copy_idx}"
                else:
                    text = f"urgent cash bonus wire money quick earn {marker} copy{copy_idx}"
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


class TestE2GridAndBuilders(unittest.TestCase):
    def test_pre_registered_18_config_grid(self) -> None:
        grid = build_e2_grid()
        self.assertEqual(len(grid), 18)
        self.assertEqual(len({s["config_id"] for s in grid}), 18)
        baselines = [s for s in grid if s["is_phase5_2_baseline"]]
        self.assertEqual(len(baselines), 2)
        self.assertEqual(
            {s["config_id"] for s in baselines},
            {"logreg__C1p0__balanced", "linear_svc__C1p0__balanced"},
        )
        for s in grid:
            pipe = build_e2_pipeline(s)
            self.assertEqual(pipe.named_steps["tfidf"].analyzer, "word")
            with self.assertRaises(NotFittedError):
                check_is_fitted(pipe.named_steps["tfidf"])
            with self.assertRaises(NotFittedError):
                check_is_fitted(pipe.named_steps["clf"])

    def test_rejects_unknown_model_family(self) -> None:
        with self.assertRaises(ValueError):
            build_e2_classifier("random_forest", C=1.0, class_weight="balanced")


class TestE2IsolationAndSelection(unittest.TestCase):
    def test_end_to_end_synthetic_18_configs_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_path, splits_path = _make_synthetic_dataset(tmp_dir)
            models_dir = tmp_dir / "models"
            json_path = tmp_dir / "e2.json"
            md_path = tmp_dir / "e2.md"
            chart_path = tmp_dir / "e2.png"

            seen_fit_texts: list[str] = []
            orig_tf_ft = TfidfVectorizer.fit_transform

            def _wrapped_ft(self, X, y=None):
                seen_fit_texts.extend(str(x) for x in X)
                return orig_tf_ft(self, X, y)

            from src.features.tfidf_features import build_word_tfidf

            def _small_vec(**kwargs):
                v = build_word_tfidf(**kwargs)
                v.set_params(min_df=1, max_df=1.0)
                return v

            with (
                patch("src.models.experiment_e2_hyperparameter_tuning.build_word_tfidf", side_effect=_small_vec),
                patch.object(TfidfVectorizer, "fit_transform", _wrapped_ft),
            ):
                results = run_e2_experiment(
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

            # Confirm test fold 0 and val fold 1 never entered TF-IDF fit_transform.
            self.assertFalse(any("e2foldmark0z" in t for t in seen_fit_texts))
            self.assertFalse(any("e2foldmark1z" in t for t in seen_fit_texts))
            self.assertEqual(len(results["configurations"]), 18)
            self.assertEqual(len(results["saved_artifacts"]), 18)
            self.assertTrue(results["test_fold_0_excluded_from_modeling_and_eval"])
            self.assertTrue(json_path.exists() and md_path.exists() and chart_path.exists())

            # Reload check on one saved pipeline ensures test/val markers absent from vocab.
            p = joblib.load(models_dir / "e2_logreg__C1p0__balanced.joblib")
            self.assertNotIn("e2foldmark0z", p.named_steps["tfidf"].vocabulary_)
            self.assertNotIn("e2foldmark1z", p.named_steps["tfidf"].vocabulary_)

            # Check JSON/MD contents.
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["grid_spec"]["n_configs"], 18)
            self.assertIn("Validation Fold `1`", md_path.read_text(encoding="utf-8"))

    def test_selection_rules_use_cv_only_not_validation(self) -> None:
        def _cfg(cid, family, C, w_lbl, is_base, prs, f1s, recs, precs, fprs, val_pr):
            folds = [
                {
                    "fold": f,
                    "pr_auc": pr,
                    "class_1": {"f1": f1, "recall": rec, "precision": prec},
                    "fpr": fpr,
                }
                for f, pr, f1, rec, prec, fpr in zip([2, 3, 4, 5, 6], prs, f1s, recs, precs, fprs)
            ]
            return {
                "config_id": cid,
                "model_family": family,
                "C": C,
                "class_weight_label": w_lbl,
                "is_phase5_2_baseline": is_base,
                "train_cv": {
                    "pr_auc": {"mean": float(np.mean(prs)), "std": float(np.std(prs, ddof=1))},
                    "roc_auc": {"mean": 0.96, "std": 0.01},
                    "f1_1": {"mean": float(np.mean(f1s)), "std": float(np.std(f1s, ddof=1))},
                    "recall_1": {"mean": float(np.mean(recs)), "std": 0.01},
                    "precision_1": {"mean": float(np.mean(precs)), "std": 0.01},
                    "fpr": {"mean": float(np.mean(fprs)), "std": 0.002},
                    "oof_metrics": {"fn": 100, "fp": 20},
                },
                "train_cv_folds": folds,
                "validation": {
                    "pr_auc": val_pr,
                    "class_1": {"f1": 0.75, "recall": 0.75, "precision": 0.75},
                    "fn": 25,
                    "fp": 25,
                },
            }

        lr_base = _cfg("lr_b", "logreg", 1.0, "balanced", True, [0.80] * 5, [0.74] * 5, [0.74] * 5, [0.74] * 5, [0.012] * 5, 0.99)
        lr_better = _cfg("lr_w", "logreg", 2.0, "balanced", False, [0.82, 0.82, 0.82, 0.81, 0.82], [0.76] * 5, [0.75] * 5, [0.77] * 5, [0.010] * 5, 0.70)
        sv_base = _cfg("sv_b", "linear_svc", 1.0, "balanced", True, [0.83] * 5, [0.76] * 5, [0.66] * 5, [0.92] * 5, [0.003] * 5, 0.82)
        sv_noisy = _cfg("sv_n", "linear_svc", 0.5, "w5", False, [0.85, 0.90, 0.80, 0.79, 0.92], [0.76] * 5, [0.66] * 5, [0.92] * 5, [0.003] * 5, 0.99)

        lr_base["vs_baseline"] = compute_vs_baseline_comparison(lr_base, lr_base)
        lr_better["vs_baseline"] = compute_vs_baseline_comparison(lr_better, lr_base)
        sv_base["vs_baseline"] = compute_vs_baseline_comparison(sv_base, sv_base)
        sv_noisy["vs_baseline"] = compute_vs_baseline_comparison(sv_noisy, sv_base)

        self.assertTrue(lr_better["vs_baseline"]["checks"]["meets_cv_selection_criteria"])
        # Despite huge validation score (0.99), high CV std blocks selection.
        self.assertFalse(sv_noisy["vs_baseline"]["checks"]["cv_std_not_inflated"])
        self.assertFalse(sv_noisy["vs_baseline"]["checks"]["meets_cv_selection_criteria"])

        recs = select_e2_recommendations([lr_base, lr_better, sv_base, sv_noisy])
        self.assertTrue(recs["any_config_met_selection_criteria"])
        self.assertEqual(recs["per_family"]["logreg"]["recommended_config_id"], "lr_w")
        self.assertFalse(recs["per_family"]["linear_svc"]["improved_over_baseline"])


if __name__ == "__main__":
    unittest.main()
