"""
Unit tests for Phase 5.2 evaluation metrics and leakage-safe baseline pipelines.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.data.create_splits import NORMALIZED_DATA_PATH, SPLIT_ASSIGNMENTS_PATH
from src.evaluation.metrics import evaluate_predictions, get_continuous_scores
from src.models.train_baselines import (
    MODEL_SPECS,
    build_baseline_pipeline,
    load_train_and_validation_only,
)


class TestEvaluationMetrics(unittest.TestCase):
    def test_exact_confusion_matrix_and_rates(self) -> None:
        # TN=3, FP=1, FN=2, TP=4 -> pos=6, neg=4
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 0, 0, 1, 1, 1, 1])
        y_score = np.array([0.1, 0.2, 0.3, 0.7, 0.35, 0.4, 0.6, 0.8, 0.85, 0.95])

        m = evaluate_predictions(y_true, y_pred, y_score)
        self.assertEqual((m["tn"], m["fp"], m["fn"], m["tp"]), (3, 1, 2, 4))
        self.assertAlmostEqual(m["class_1"]["precision"], 4 / 5)
        self.assertAlmostEqual(m["class_1"]["recall"], 4 / 6)
        self.assertAlmostEqual(m["fn_rate"], 2 / 6)
        self.assertAlmostEqual(m["fpr"], 1 / 4)
        self.assertAlmostEqual(m["accuracy_secondary"], 7 / 10)
        self.assertIsNotNone(m["roc_auc"])
        self.assertIsNotNone(m["pr_auc"])

    def test_all_zero_predictions_no_crash(self) -> None:
        y_true = np.array([0, 0, 0, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 0])
        y_score = np.zeros(5)

        m = evaluate_predictions(y_true, y_pred, y_score)
        self.assertEqual((m["tn"], m["fp"], m["fn"], m["tp"]), (3, 0, 2, 0))
        self.assertEqual(m["class_1"]["precision"], 0.0)
        self.assertEqual(m["class_1"]["recall"], 0.0)
        self.assertEqual(m["class_1"]["f1"], 0.0)
        self.assertAlmostEqual(m["roc_auc"], 0.5)
        self.assertAlmostEqual(m["pr_auc"], 0.4)

    def test_rejects_non_binary_labels(self) -> None:
        valid = np.array([0, 1, 0, 1])
        for bad_labels in [
            np.array([0, 1, 2, 1]),
            np.array([-1, 0, 1, 0]),
            np.array([0.0, 0.5, 1.0, 0.0]),
            np.array([0.0, np.nan, 1.0, 0.0]),
            np.array(["0", "1", "0", "1"]),
            np.array([[0, 1], [0, 1]]),
            np.array([], dtype=int),
        ]:
            with self.assertRaises(ValueError):
                evaluate_predictions(bad_labels, valid)
            with self.assertRaises(ValueError):
                evaluate_predictions(valid, bad_labels)

    def test_rejects_invalid_y_score_shape_and_non_finite(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        for bad_score in [
            np.array([0.1, 0.2, 0.9]),                   # wrong length
            np.array([[0.1, 0.9], [0.2, 0.8]]),          # wrong ndim/shape
            np.array([0.1, np.nan, 0.8, 0.9]),           # NaN
            np.array([0.1, np.inf, 0.8, 0.9]),           # +inf
            np.array([-np.inf, 0.2, 0.8, 0.9]),          # -inf
        ]:
            with self.assertRaises(ValueError):
                evaluate_predictions(y_true, y_pred, bad_score)

    def test_get_continuous_scores_requires_positive_class_1(self) -> None:
        class _SingleClassProba:
            classes_ = np.array([0])

            def predict_proba(self, X):
                return np.ones((len(X), 1))

        class _NoClassesProba:
            def predict_proba(self, X):
                return np.ones((len(X), 2)) * 0.5

        class _SingleClassMargin:
            classes_ = np.array([0])

            def decision_function(self, X):
                return np.zeros(len(X))

        for bad_est in [_SingleClassProba(), _NoClassesProba(), _SingleClassMargin()]:
            with self.assertRaises(ValueError):
                get_continuous_scores(bad_est, [[1.0], [2.0]])


class TestBaselinePipelinesAndLeakageGuard(unittest.TestCase):
    def test_all_pipelines_unfitted_and_word_only(self) -> None:
        for model_name, _ in MODEL_SPECS:
            pipe = build_baseline_pipeline(model_name)
            with self.assertRaises(NotFittedError):
                check_is_fitted(pipe.named_steps["tfidf"])
            with self.assertRaises(NotFittedError):
                check_is_fitted(pipe.named_steps["clf"])
            self.assertEqual(pipe.named_steps["tfidf"].analyzer, "word")

    def test_tfidf_vocabulary_excludes_validation_only_tokens(self) -> None:
        X_train = [
            "trainalpha team building software products",
            "trainalpha engineer python backend apis",
            "trainalpha developer cloud services",
            "trainbeta urgent cash bonus __url__ !!",
            "trainbeta earn money weekly __email__ !!",
            "trainbeta remote data entry bonus !!",
        ]
        y_train = np.array([0, 0, 0, 1, 1, 1])
        X_val = ["secretvalonlytoken never seen during fit"]

        pipe = build_baseline_pipeline("logreg_default")
        pipe.named_steps["tfidf"].set_params(min_df=1, max_df=1.0)
        pipe.fit(X_train, y_train)
        vocab = set(pipe.named_steps["tfidf"].vocabulary_.keys())
        self.assertIn("trainalpha", vocab)
        self.assertNotIn("secretvalonlytoken", vocab)

        scores, stype = get_continuous_scores(pipe, X_val)
        self.assertEqual(stype, "predict_proba")
        self.assertEqual(scores.shape, (1,))

        svm = build_baseline_pipeline("linear_svc_balanced")
        svm.named_steps["tfidf"].set_params(min_df=1, max_df=1.0)
        svm.fit(X_train, y_train)
        svm_scores, svm_type = get_continuous_scores(svm, X_val)
        self.assertEqual(svm_type, "decision_function")
        self.assertEqual(svm_scores.shape, (1,))

    def test_loader_excludes_locked_test_split_synthetic(self) -> None:
        rows = [
            # Locked test split (fold 0) — must be excluded from both returned frames.
            {"job_id": 1, "dup_group_id": "G_TEST_1", "label": 0, "fold": 0, "split": "test", "normalized_text": "lockedtestonlysentinel alpha"},
            {"job_id": 2, "dup_group_id": "G_TEST_2", "label": 1, "fold": 0, "split": "test", "normalized_text": "lockedtestonlysentinel beta"},
            # Validation split (fold 1).
            {"job_id": 3, "dup_group_id": "G_VAL_1", "label": 0, "fold": 1, "split": "validation", "normalized_text": "validation legit engineer"},
            {"job_id": 4, "dup_group_id": "G_VAL_2", "label": 1, "fold": 1, "split": "validation", "normalized_text": "validation suspicious fee"},
        ]
        # Train split (folds 2..6), two distinct groups per fold.
        job_id = 5
        for fold in (2, 3, 4, 5, 6):
            for idx, lbl in enumerate((0, 1)):
                rows.append(
                    {
                        "job_id": job_id,
                        "dup_group_id": f"G_TR_{fold}_{idx}",
                        "label": lbl,
                        "fold": fold,
                        "split": "train",
                        "normalized_text": f"train fold {fold} sample {idx}",
                    }
                )
                job_id += 1

        df_all = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            norm_path = tmp_dir / "normalized.csv"
            splits_path = tmp_dir / "splits.csv"
            df_all[["job_id", "normalized_text", "label", "dup_group_id"]].to_csv(norm_path, index=False)
            df_all[["job_id", "dup_group_id", "label", "fold", "split"]].to_csv(splits_path, index=False)

            train_df, val_df, meta = load_train_and_validation_only(
                data_path=norm_path,
                splits_path=splits_path,
            )

        self.assertEqual(len(train_df), 10)
        self.assertEqual(len(val_df), 2)
        self.assertTrue((train_df["split"] == "train").all())
        self.assertTrue((val_df["split"] == "validation").all())
        self.assertEqual(set(train_df["fold"].unique()), {2, 3, 4, 5, 6})
        self.assertEqual(set(val_df["fold"].unique()), {1})
        self.assertFalse((train_df["fold"] == 0).any())
        self.assertFalse((val_df["fold"] == 0).any())
        self.assertEqual(meta["locked_test_rows_excluded"], 2)
        self.assertEqual(meta["train_rows"], 10)
        self.assertEqual(meta["validation_rows"], 2)
        self.assertEqual(meta["train_groups"], 10)
        self.assertEqual(meta["validation_groups"], 2)
        self.assertEqual(meta["train_suspicious"], 5)
        self.assertEqual(meta["validation_suspicious"], 1)
        self.assertTrue(
            set(train_df["dup_group_id"]).isdisjoint(set(val_df["dup_group_id"]))
        )
        self.assertTrue(
            set(train_df["dup_group_id"]).isdisjoint({"G_TEST_1", "G_TEST_2"})
        )
        self.assertTrue(
            set(val_df["dup_group_id"]).isdisjoint({"G_TEST_1", "G_TEST_2"})
        )
        self.assertFalse(
            train_df["normalized_text"].str.contains("lockedtestonlysentinel").any()
        )
        self.assertFalse(
            val_df["normalized_text"].str.contains("lockedtestonlysentinel").any()
        )

    def test_loader_excludes_locked_test_split(self) -> None:
        if not (NORMALIZED_DATA_PATH.exists() and SPLIT_ASSIGNMENTS_PATH.exists()):
            self.skipTest(
                "Processed dataset or split manifest not present locally; "
                "skipping real-dataset loader integration test."
            )
        train_df, val_df, meta = load_train_and_validation_only()
        self.assertTrue((train_df["split"] == "train").all())
        self.assertTrue((val_df["split"] == "validation").all())
        self.assertFalse((train_df["fold"] == 0).any())
        self.assertFalse((val_df["fold"] == 0).any())
        self.assertEqual(meta["locked_test_rows_excluded"], 2268)
        self.assertTrue(
            set(train_df["dup_group_id"]).isdisjoint(set(val_df["dup_group_id"]))
        )


if __name__ == "__main__":
    unittest.main()
