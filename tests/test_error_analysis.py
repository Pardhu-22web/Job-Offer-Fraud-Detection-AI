"""
Unit and integration tests for Phase 6.1 validation-only baseline error analysis.
"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.evaluation.error_analysis import (
    DIAGNOSTIC_RAW_TEXT_COLS,
    NON_DUMMY_MODELS,
    assign_error_buckets,
    classify_term_privacy,
    compute_aggregate_error_term_drivers,
    compute_cross_model_overlap,
    compute_group_concentration,
    compute_linear_top_contributions,
    compute_text_characteristics,
    load_validation_only_with_diagnostics,
    load_verified_baseline_pipeline,
    run_error_analysis,
    score_summary_by_bucket,
    slice_error_summary,
    verify_reproduced_metrics,
)
from src.evaluation.metrics import evaluate_predictions, get_continuous_scores
from src.models.train_baselines import MODEL_SPECS, MODELS_DIR


def _write_synthetic_bundle(
    tmp_dir: Path,
    splits_rows: list[dict],
    norm_rows: list[dict],
    raw_rows: list[dict] | None = None,
) -> tuple[Path, Path, Path | None]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    splits_path = tmp_dir / "splits.csv"
    norm_path = tmp_dir / "norm.csv"
    pd.DataFrame(splits_rows).to_csv(splits_path, index=False)
    pd.DataFrame(norm_rows).to_csv(norm_path, index=False)
    raw_path: Path | None = None
    if raw_rows is not None:
        raw_path = tmp_dir / "raw.csv"
        pd.DataFrame(raw_rows).to_csv(raw_path, index=False)
    return splits_path, norm_path, raw_path


def _base_splits_and_norm() -> tuple[list[dict], list[dict], list[dict]]:
    splits = [
        {"job_id": 1, "dup_group_id": "G_TEST", "label": 0, "group_has_label_conflict": False, "fold": 0, "split": "test"},
        {"job_id": 2, "dup_group_id": "G_VAL_1", "label": 1, "group_has_label_conflict": False, "fold": 1, "split": "validation"},
        {"job_id": 3, "dup_group_id": "G_VAL_2", "label": 0, "group_has_label_conflict": False, "fold": 1, "split": "validation"},
        {"job_id": 4, "dup_group_id": "G_TR", "label": 0, "group_has_label_conflict": False, "fold": 2, "split": "train"},
    ]
    norm = [
        {
            "job_id": r["job_id"],
            "message_text": f"SECRET_TEST_BODY_{r['job_id']}" if r["fold"] == 0 else f"VAL_BODY_SENTINEL_{r['job_id']} hr@secretcorp.com https://phish.example.com +919876543210 #URL_abcdef012345",
            "normalized_text": "testonlysentinel" if r["fold"] == 0 else (
                "urgent bonus cash hr@secretcorp.com https://phish.example.com 555-9876 rareentityxyz"
                if r["label"] == 1
                else "software engineer python team hr@secretcorp.com"
            ),
            "label": r["label"],
            "dup_group_id": r["dup_group_id"],
            "dup_group_size": 1,
            "is_near_dup_group": False,
            "group_has_label_conflict": False,
            "group_match_reason": "singleton",
            "max_jaccard_in_group": 0.0,
            "category": "job_offer",
            "source_type": "real_public",
            "source_name": "EMSCAD",
        }
        for r in splits
    ]
    raw = [
        {
            "job_id": r["job_id"],
            "title": f"RAW_TITLE_SENTINEL_{r['job_id']}",
            "company_profile": "" if r["job_id"] == 2 else "RAW_COMPANY_SENTINEL",
            "description": f"RAW_DESC_SENTINEL_{r['job_id']}",
            "requirements": "Req",
            "benefits": "",
            "salary_range": "",
            "telecommuting": 0,
            "has_company_logo": 0 if r["job_id"] == 2 else 1,
            "has_questions": 1,
        }
        for r in splits
    ]
    return splits, norm, raw


def _build_synthetic_models_and_metrics(tmp_dir: Path, X_val: np.ndarray, y_val: np.ndarray) -> tuple[Path, Path]:
    models_dir = tmp_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    X_fit = [
        "software engineer python backend team",
        "backend developer cloud team python",
        "senior analyst financial team office",
        "urgent cash bonus instant wire",
        "easy money urgent bonus remote",
        "bonus cash quick earn today",
    ]
    y_fit = np.array([0, 0, 0, 1, 1, 1])

    def _clf(name: str):
        if name == "dummy_most_frequent":
            return DummyClassifier(strategy="most_frequent")
        if name == "logreg_default":
            return LogisticRegression(max_iter=500, random_state=42)
        if name == "logreg_balanced":
            return LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
        if name == "multinomial_nb":
            return MultinomialNB(alpha=1.0)
        if name == "linear_svc_default":
            return LinearSVC(random_state=42)
        return LinearSVC(class_weight="balanced", random_state=42)

    entries = []
    for name, display in MODEL_SPECS:
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(analyzer="word", token_pattern=r"(?u)[^\s]+", ngram_range=(1, 2))),
                ("clf", _clf(name)),
            ]
        )
        pipe.fit(X_fit, y_fit)
        joblib.dump(pipe, models_dir / f"{name}.joblib")
        y_pred = np.asarray(pipe.predict(X_val), dtype=int)
        y_score, score_type = get_continuous_scores(pipe, X_val)
        metrics = evaluate_predictions(y_val, y_pred, y_score)
        entries.append(
            {
                "model_name": name,
                "display_name": display,
                "score_type": score_type,
                "vocab_size": len(pipe.named_steps["tfidf"].vocabulary_),
                "validation": metrics,
            }
        )

    metrics_path = tmp_dir / "baseline_metrics.json"
    metrics_path.write_text(json.dumps({"models": entries}, indent=2), encoding="utf-8")
    return models_dir, metrics_path


class TestErrorBucketValidation(unittest.TestCase):
    def test_valid_binary_inputs(self) -> None:
        self.assertEqual(assign_error_buckets([0, 0, 1, 1], [0, 1, 0, 1]).tolist(), ["TN", "FP", "FN", "TP"])
        self.assertEqual(assign_error_buckets([False, True], [True, True]).tolist(), ["FP", "TP"])
        self.assertEqual(assign_error_buckets([0.0, 1.0], [0.0, 1.0]).tolist(), ["TN", "TP"])

    def test_rejects_invalid_labels_predictions_and_shapes(self) -> None:
        valid = np.array([0, 1, 0, 1])
        invalid_cases = [
            np.array([0, 1, 2, 1]),
            np.array([-1, 0, 1, 0]),
            np.array([0.0, 0.5, 1.0, 0.0]),
            np.array([0.0, np.nan, 1.0, 0.0]),
            np.array([0.0, np.inf, 1.0, 0.0]),
            np.array([0 + 0j, 1 + 0j, 0 + 0j, 1 + 0j]),
            np.array([None, 0, 1, 0], dtype=object),
            np.array(["0", "1", "0", "1"]),
            np.array([[0, 1], [0, 1]]),
            np.array(1),
            np.array([], dtype=int),
        ]
        for bad in invalid_cases:
            with self.assertRaises(ValueError):
                assign_error_buckets(bad, valid)
            with self.assertRaises(ValueError):
                assign_error_buckets(valid, bad)

        with self.assertRaises(ValueError):
            assign_error_buckets(np.array([0, 1]), np.array([0, 1, 1]))


class TestPrivacyAndAttribution(unittest.TestCase):
    def test_classify_term_privacy_blocks_contact_hash_and_rare_terms(self) -> None:
        self.assertIsNone(classify_term_privacy("__url__", idf_value=9.0, max_export_idf=6.2))
        self.assertIsNone(classify_term_privacy("__url__ __email__", idf_value=9.0, max_export_idf=6.2))
        self.assertIsNone(classify_term_privacy("data entry", idf_value=4.9, max_export_idf=6.2))

        for unsafe in [
            "jobs@acme.com",
            "mailto:hr",
            "https://evil.com",
            "www.scam.org",
            "portal.com",
            "portal.de",
            "http",
            "www",
            "mailto",
            "gmail com",
            "yahoo com",
            "co uk",
            "+919876543210",
            "555-1234",
            "555 1234",
            "1234-5678",
            "12 345 6789",
            "123456",
            "#url_12345678",
            "url abcd1234",
            "deadbeef1234",
        ]:
            self.assertEqual(classify_term_privacy(unsafe, idf_value=2.0, max_export_idf=6.2), "pattern_redacted", unsafe)

        self.assertEqual(classify_term_privacy("acmecorp", idf_value=7.1, max_export_idf=6.2), "rare_term_suppressed")

    def test_linear_top_contributions_exact_and_filters_unsafe_terms(self) -> None:
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(token_pattern=r"(?u)[^\s]+")),
                ("clf", LogisticRegression()),
            ]
        )
        pipe.fit(
            [
                "software engineer python team",
                "backend cloud engineer",
                "urgent bonus hr@corp.com https://evil.com",
                "easy money bonus 555-1234",
            ],
            [0, 0, 1, 1],
        )
        sample = "urgent bonus engineer hr@corp.com https://evil.com 555-1234"
        contrib = compute_linear_top_contributions(pipe, sample, top_k=6, max_export_idf=6.2)
        expected_margin = float(pipe.decision_function([sample])[0])
        self.assertAlmostEqual(contrib["linear_logit_or_margin"], expected_margin, places=4)
        self.assertGreater(contrib["redacted_terms_count"], 0)
        exported_terms = [t["term"] for t in contrib["top_positive_terms"] + contrib["top_negative_terms"]]
        for bad in ("hr@corp.com", "https://evil.com", "555-1234"):
            self.assertNotIn(bad, exported_terms)

    def test_aggregate_error_term_drivers_empty_and_filtered(self) -> None:
        pipe = Pipeline([("tfidf", TfidfVectorizer(token_pattern=r"(?u)[^\s]+")), ("clf", LogisticRegression())])
        pipe.fit(["legit team", "scam hr@bad.com"], [0, 1])

        empty = compute_aggregate_error_term_drivers(pipe, [])
        self.assertEqual(empty["n_rows"], 0)
        self.assertEqual(empty["top_positive_terms"], [])
        self.assertEqual(empty["top_negative_terms"], [])

        res = compute_aggregate_error_term_drivers(pipe, ["scam hr@bad.com"], max_export_idf=6.2)
        self.assertGreaterEqual(res["redacted_terms_count"], 1)
        exported = [t["term"] for t in res["top_positive_terms"] + res["top_negative_terms"]]
        self.assertNotIn("hr@bad.com", exported)


class TestSlicesOverlapAndGroups(unittest.TestCase):
    def test_empty_slices_and_zero_denominators(self) -> None:
        df = pd.DataFrame(
            {
                "job_id": [1, 2, 3],
                "dup_group_id": ["G1", "G2", "G3"],
                "label": [0, 0, 1],
                "bucket_m": ["TN", "TN", "FN"],
                "flag": [True, True, False],
            }
        )
        # Missing ordered value is omitted cleanly
        self.assertEqual(slice_error_summary(df, "flag", "bucket_m", ordered_values=[]), [])
        slices = {r["slice_value"]: r for r in slice_error_summary(df, "flag", "bucket_m", ordered_values=[True, False])}
        # Only legit rows in True slice -> susp_n==0, tp+fp==0
        self.assertIsNone(slices[True]["recall_1"])
        self.assertIsNone(slices[True]["fn_rate"])
        self.assertIsNone(slices[True]["precision_1"])
        self.assertAlmostEqual(slices[True]["fpr"], 0.0)
        # Only susp row in False slice -> legit_n==0
        self.assertIsNone(slices[False]["fpr"])
        self.assertAlmostEqual(slices[False]["fn_rate"], 1.0)
        self.assertIsNone(slices[False]["precision_1"])

    def test_duplicate_group_concentration(self) -> None:
        df = pd.DataFrame(
            {
                "job_id": [1, 2, 3, 4, 5, 6],
                "dup_group_id": ["GA", "GA", "GA", "GB", "GC", "GD"],
                "group_size_bin": ["2-5", "2-5", "2-5", "1 (singleton)", "1 (singleton)", "1 (singleton)"],
                "is_near_dup_group": [True, True, True, False, False, False],
                "group_match_reason": ["jaccard", "jaccard", "jaccard", "singleton", "singleton", "singleton"],
                "label": [1, 1, 1, 1, 0, 0],
                "bucket_m": ["FN", "FN", "TP", "FN", "FP", "TN"],
            }
        )
        gc = compute_group_concentration(df, "bucket_m", top_k=5)
        self.assertEqual(gc["total_groups_with_any_fn"], 2)
        self.assertEqual(gc["total_groups_with_any_fp"], 1)
        self.assertEqual(gc["top_fn_groups"][0]["dup_group_id"], "GA")
        self.assertEqual(gc["top_fn_groups"][0]["fn"], 2)
        self.assertEqual(gc["top_fp_groups"][0]["dup_group_id"], "GC")

    def test_cross_model_overlap(self) -> None:
        df = pd.DataFrame(
            {
                "job_id": [10, 11, 12],
                "dup_group_id": ["G1", "G2", "G3"],
                "label": [1, 1, 0],
                "bucket_logreg_default": ["FN", "FN", "TN"],
                "bucket_logreg_balanced": ["FN", "TP", "FP"],
                "bucket_multinomial_nb": ["FN", "FN", "TN"],
                "bucket_linear_svc_default": ["FN", "FN", "TN"],
                "bucket_linear_svc_balanced": ["FN", "FN", "FP"],
            }
        )
        ov = compute_cross_model_overlap(df)
        self.assertEqual(ov["models_compared"], list(NON_DUMMY_MODELS))
        self.assertEqual(ov["suspicious_fn_count_distribution"]["missed_by_5_of_5"], 1)
        self.assertEqual(ov["missed_by_all_5_job_ids"], [10])
        self.assertEqual(ov["primary_pair_agreement"]["both_fn"], 1)
        self.assertEqual(ov["primary_pair_agreement"]["only_linear_svc_balanced_fn"], 1)
        self.assertEqual(ov["primary_pair_agreement"]["both_fp"], 1)
        self.assertEqual(ov["flagged_by_2plus_models_job_ids"], [12])
        self.assertEqual(ov["pairwise_fn_overlap"]["logreg_balanced"]["linear_svc_balanced"], 1)
        self.assertEqual(ov["pairwise_fp_overlap"]["logreg_balanced"]["linear_svc_balanced"], 1)

    def test_text_characteristics_and_score_summary(self) -> None:
        val_data = pd.DataFrame(
            {
                "job_id": [10, 11],
                "dup_group_id": ["G10", "G11"],
                "label": [0, 1],
                "message_text": ["Hello &amp; welcome <p>Engineer</p> #URL_12345678#", "URGENT $ 500 BONUS !!"],
                "normalized_text": ["hello welcome engineer __url__", "urgent $ 500 bonus !! unseenxyz"],
            }
        )
        vec = TfidfVectorizer(token_pattern=r"(?u)(?:__url__|\$|!{2,}|\w+)").fit(
            ["hello welcome engineer __url__", "urgent $ 500 bonus !!"]
        )
        chars = compute_text_characteristics(val_data, tfidf_vectorizer=vec)
        self.assertNotIn("message_text", chars.columns)
        self.assertNotIn("normalized_text", chars.columns)
        self.assertTrue(bool(chars.loc[0, "has_url"]))
        self.assertTrue(bool(chars.loc[0, "raw_has_html_entity"]))
        self.assertTrue(bool(chars.loc[0, "raw_has_html_tag"]))
        self.assertTrue(bool(chars.loc[0, "raw_has_emscad_placeholder"]))
        self.assertTrue(bool(chars.loc[1, "has_currency"]))
        self.assertTrue(bool(chars.loc[1, "has_urgency_punct"]))
        self.assertAlmostEqual(float(chars.loc[0, "tfidf_oov_rate"]), 0.0)
        self.assertGreater(float(chars.loc[1, "tfidf_oov_rate"]), 0.0)

        ss = score_summary_by_bucket(np.array([0.1, 0.4]), np.array(["TN", "FN"]))
        self.assertEqual(ss["TN"]["count"], 1)
        self.assertEqual(ss["FP"]["count"], 0)
        self.assertAlmostEqual(ss["FN"]["median"], 0.4)


class TestLoaderValidationAndFreshReports(unittest.TestCase):
    def test_verify_reproduced_metrics_passes_and_detects_mismatch(self) -> None:
        base = {
            "n_samples": 10, "tn": 5, "fp": 1, "fn": 1, "tp": 3,
            "class_0": {"precision": 5 / 6, "recall": 5 / 6, "f1": 5 / 6, "support": 6},
            "class_1": {"precision": 3 / 4, "recall": 3 / 4, "f1": 3 / 4, "support": 4},
            "fn_rate": 0.25, "fpr": 1 / 6, "macro_f1": 0.79,
            "accuracy_secondary": 0.8, "roc_auc": 0.9, "pr_auc": 0.85,
        }
        stored = {"score_type": "predict_proba", "validation": base}
        self.assertEqual(verify_reproduced_metrics("logreg_balanced", base, "predict_proba", stored), [])
        errs = verify_reproduced_metrics("logreg_balanced", {**base, "fn": 2, "tp": 2, "roc_auc": 0.88}, "decision_function", stored)
        self.assertGreaterEqual(len(errs), 4)

    def test_safe_loader_rejects_disallowed_and_unfitted(self) -> None:
        with self.assertRaises(ValueError):
            load_verified_baseline_pipeline("../evil_model")
        with self.assertRaises(ValueError):
            load_verified_baseline_pipeline("not_in_allowlist")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            joblib.dump(Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())]), tmp_dir / "logreg_balanced.joblib")
            with self.assertRaises(Exception):
                load_verified_baseline_pipeline("logreg_balanced", models_dir=tmp_dir)
            char_pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer="char_wb")), ("clf", LogisticRegression())])
            char_pipe.fit(["legit job posting", "scam urgent cash"], [0, 1])
            joblib.dump(char_pipe, tmp_dir / "logreg_balanced.joblib")
            with self.assertRaises(ValueError):
                load_verified_baseline_pipeline("logreg_balanced", models_dir=tmp_dir)

    def test_raw_alignment_duplicate_ids_and_malformed_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            splits, norm, raw = _base_splits_and_norm()

            # Valid baseline load + raw_path=None
            sp, np_, rp = _write_synthetic_bundle(tmp_dir, splits, norm, raw)
            val_data, val_diag, meta = load_validation_only_with_diagnostics(np_, sp, rp)
            self.assertEqual(val_data["job_id"].tolist(), [2, 3])
            self.assertTrue(meta["non_validation_rows_transiently_parsed_then_discarded"])
            self.assertEqual(meta["test_fold_0_rows_in_analysis_df"], 0)
            self.assertEqual(meta["raw_rows_scanned_chunked"], 4)
            self.assertEqual(meta["raw_train_rows_discarded_during_chunk_filter"], 1)
            self.assertEqual(meta["raw_test_fold_0_rows_discarded_during_chunk_filter"], 1)
            for col in DIAGNOSTIC_RAW_TEXT_COLS:
                self.assertNotIn(col, val_diag.columns)

            _, _, meta_no_raw = load_validation_only_with_diagnostics(np_, sp, None)
            self.assertFalse(meta_no_raw["raw_diagnostics_available"])
            self.assertEqual(meta_no_raw["raw_rows_scanned_chunked"], 0)

            # Inconsistent split/fold mapping in split manifest
            bad_splits = [dict(r) for r in splits]
            bad_splits[1]["fold"] = 2
            sp_bad_fold, _, _ = _write_synthetic_bundle(tmp_dir / "b_fold", bad_splits, norm, raw)
            with self.assertRaises(ValueError):
                load_validation_only_with_diagnostics(np_, sp_bad_fold, rp)

            # Non-binary label in split manifest
            bad_lbl_splits = [dict(r) for r in splits]
            bad_lbl_splits[1]["label"] = 2
            sp_bad_lbl, _, _ = _write_synthetic_bundle(tmp_dir / "b_lbl", bad_lbl_splits, norm, raw)
            with self.assertRaises(ValueError):
                load_validation_only_with_diagnostics(np_, sp_bad_lbl, rp)

            # Non-binary flag in raw CSV
            bad_flag_raw = [dict(r) for r in raw]
            bad_flag_raw[1]["has_company_logo"] = 2
            _, _, rp_bad_flag = _write_synthetic_bundle(tmp_dir / "b_flag", splits, norm, bad_flag_raw)
            with self.assertRaises(ValueError):
                load_validation_only_with_diagnostics(np_, sp, rp_bad_flag)

            # Null job_id in normalized CSV
            null_norm = [dict(r) for r in norm]
            null_norm[0]["job_id"] = None
            _, np_null, _ = _write_synthetic_bundle(tmp_dir / "n_norm", splits, null_norm, raw)
            with self.assertRaises(ValueError):
                load_validation_only_with_diagnostics(np_null, sp, rp)

            # Duplicate job_id in split manifest
            sp_dup, _, _ = _write_synthetic_bundle(tmp_dir / "d_sp", [*splits, splits[0]], norm, raw)
            with self.assertRaises(ValueError):
                load_validation_only_with_diagnostics(np_, sp_dup, rp)

            # Duplicate validation job_id in normalized CSV
            _, np_dup, _ = _write_synthetic_bundle(tmp_dir / "d_np", splits, [*norm, norm[1]], raw)
            with self.assertRaises(ValueError):
                load_validation_only_with_diagnostics(np_dup, sp, rp)

            # Duplicate validation job_id in raw CSV
            _, _, rp_dup = _write_synthetic_bundle(tmp_dir / "d_rp", splits, norm, [*raw, raw[1]])
            with self.assertRaises(ValueError):
                load_validation_only_with_diagnostics(np_, sp, rp_dup)

            # Missing validation job_id in raw CSV
            _, _, rp_miss = _write_synthetic_bundle(tmp_dir / "m_rp", splits, norm, [r for r in raw if r["job_id"] != 2])
            with self.assertRaises(ValueError):
                load_validation_only_with_diagnostics(np_, sp, rp_miss)

            # Group mismatch between normalized and split manifest
            bad_norm = [dict(r) for r in norm]
            bad_norm[1]["dup_group_id"] = "WRONG_GROUP"
            _, np_bad_grp, _ = _write_synthetic_bundle(tmp_dir / "b_grp", splits, bad_norm, raw)
            with self.assertRaises(ValueError):
                load_validation_only_with_diagnostics(np_bad_grp, sp, rp)

            # Missing required column in raw CSV
            bad_raw_path = tmp_dir / "bad_raw.csv"
            pd.DataFrame(raw).drop(columns=["company_profile"]).to_csv(bad_raw_path, index=False)
            with self.assertRaises(ValueError):
                load_validation_only_with_diagnostics(np_, sp, bad_raw_path)

            # Missing files
            with self.assertRaises(FileNotFoundError):
                load_validation_only_with_diagnostics(tmp_dir / "nope.csv", sp, rp)

            # Empty split manifest
            empty_sp = tmp_dir / "empty_sp.csv"
            pd.DataFrame(columns=["job_id", "dup_group_id", "label", "fold", "split"]).to_csv(empty_sp, index=False)
            with self.assertRaises(ValueError):
                load_validation_only_with_diagnostics(np_, empty_sp, rp)

    def test_fresh_report_generation_privacy_and_test_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            splits, norm, raw = _base_splits_and_norm()
            sp, np_, rp = _write_synthetic_bundle(tmp_dir, splits, norm, raw)

            val_ids_order = {r["job_id"] for r in splits if r["fold"] == 1}
            val_norm = [r["normalized_text"] for r in sorted(norm, key=lambda x: x["job_id"]) if r["job_id"] in val_ids_order]
            val_y = np.array([r["label"] for r in sorted(norm, key=lambda x: x["job_id"]) if r["job_id"] in val_ids_order])
            models_dir, metrics_path = _build_synthetic_models_and_metrics(tmp_dir, np.array(val_norm), val_y)

            out_json = tmp_dir / "out.json"
            out_md = tmp_dir / "out.md"
            out_csv = tmp_dir / "out.csv"
            out_c1 = tmp_dir / "c1.png"
            out_c2 = tmp_dir / "c2.png"

            seen_model_inputs: list[str] = []
            orig_predict = Pipeline.predict

            def _spy_predict(self, X, **params):
                seen_model_inputs.extend(str(x) for x in X)
                return orig_predict(self, X, **params)

            with patch.object(Pipeline, "predict", _spy_predict):
                analysis = run_error_analysis(
                    normalized_path=np_,
                    splits_path=sp,
                    raw_path=rp,
                    models_dir=models_dir,
                    baseline_metrics_path=metrics_path,
                    write_outputs=True,
                    json_path=out_json,
                    md_path=out_md,
                    csv_path=out_csv,
                    chart_scores_path=out_c1,
                    chart_slices_path=out_c2,
                )

            # Confirm test fold 0 text never entered model inputs
            self.assertTrue(analysis["test_fold_0_excluded_from_retained_data_and_models"])
            self.assertIn("transiently", analysis["test_fold_0_isolation_definition"].lower())
            self.assertTrue(analysis["isolation_meta"]["non_validation_rows_transiently_parsed_then_discarded"])
            self.assertEqual(analysis["isolation_meta"]["raw_test_fold_0_rows_discarded_during_chunk_filter"], 1)
            self.assertFalse(any("testonlysentinel" in x for x in seen_model_inputs))
            self.assertFalse(any("SECRET_TEST_BODY" in x for x in seen_model_inputs))

            # Inspect freshly written CSV, JSON, and Markdown
            self.assertTrue(out_c1.exists() and out_c2.exists())
            df_csv = pd.read_csv(out_csv)
            self.assertEqual(df_csv["job_id"].tolist(), [2, 3])
            for col in ("message_text", "normalized_text", *DIAGNOSTIC_RAW_TEXT_COLS):
                self.assertNotIn(col, df_csv.columns)

            json_raw = out_json.read_text(encoding="utf-8")
            json_obj = json.loads(json_raw)
            self.assertEqual(_find_forbidden_keys(json_obj), [])
            self.assertTrue(json_obj["isolation_meta"]["non_validation_rows_transiently_parsed_then_discarded"])
            self.assertIn("transiently parses non-validation rows", out_md.read_text(encoding="utf-8").lower())
            md_raw = out_md.read_text(encoding="utf-8")
            for payload in (json_raw, md_raw, out_csv.read_text(encoding="utf-8")):
                for sentinel in [
                    "SECRET_TEST_BODY",
                    "VAL_BODY_SENTINEL",
                    "RAW_TITLE_SENTINEL",
                    "RAW_COMPANY_SENTINEL",
                    "RAW_DESC_SENTINEL",
                    "hr@secretcorp.com",
                    "https://phish.example.com",
                    "+919876543210",
                    "555-9876",
                    "#URL_abcdef012345",
                    "testonlysentinel",
                ]:
                    self.assertNotIn(sentinel, payload)


def _find_forbidden_keys(obj: object, prefix: str = "") -> list[str]:
    forbidden = {
        "message_text",
        "normalized_text",
        "preview",
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits",
        "salary_range",
    }
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if str(k) in forbidden:
                hits.append(path)
            hits.extend(_find_forbidden_keys(v, path))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            hits.extend(_find_forbidden_keys(item, f"{prefix}[{i}]"))
    return hits


def _collect_exported_terms(obj: object) -> list[str]:
    terms: list[str] = []
    if isinstance(obj, dict):
        if "term" in obj and isinstance(obj["term"], str):
            terms.append(obj["term"])
        for v in obj.values():
            terms.extend(_collect_exported_terms(v))
    elif isinstance(obj, list):
        for item in obj:
            terms.extend(_collect_exported_terms(item))
    return terms


class TestPhase61LocalArtifacts(unittest.TestCase):
    def test_fresh_real_validation_reproduction_and_privacy(self) -> None:
        if not (MODELS_DIR / "logreg_balanced.joblib").exists():
            self.skipTest("Baseline joblib artifacts not present locally.")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_json = tmp_dir / "ea.json"
            out_md = tmp_dir / "ea.md"
            out_csv = tmp_dir / "ea.csv"
            out_c1 = tmp_dir / "c1.png"
            out_c2 = tmp_dir / "c2.png"

            analysis = run_error_analysis(
                write_outputs=True,
                json_path=out_json,
                md_path=out_md,
                csv_path=out_csv,
                chart_scores_path=out_c1,
                chart_slices_path=out_c2,
            )
            self.assertTrue(analysis["models_reproduced_exactly"])
            self.assertTrue(analysis["test_fold_0_excluded_from_retained_data_and_models"])
            self.assertEqual(analysis["isolation_meta"]["test_fold_0_rows_in_analysis_df"], 0)
            self.assertEqual(analysis["isolation_meta"]["raw_test_fold_0_rows_discarded_during_chunk_filter"], 2268)
            self.assertEqual(analysis["isolation_meta"]["validation_rows_loaded"], 2266)
            self.assertEqual(len(analysis["reproduction_table"]), 6)
            self.assertTrue(all(r["exact_match"] for r in analysis["reproduction_table"]))

            df_csv = pd.read_csv(out_csv)
            for col in ("message_text", "normalized_text", *DIAGNOSTIC_RAW_TEXT_COLS):
                self.assertNotIn(col, df_csv.columns)
            self.assertTrue((df_csv["fold"] == 1).all())
            self.assertTrue((df_csv["split"] == "validation").all())

            j_text = out_json.read_text(encoding="utf-8")
            j_obj = json.loads(j_text)
            md_text = out_md.read_text(encoding="utf-8")
            self.assertEqual(_find_forbidden_keys(j_obj), [])
            exported_terms = _collect_exported_terms(j_obj)
            for term in exported_terms:
                self.assertIsNone(
                    classify_term_privacy(term, idf_value=None, max_export_idf=None),
                    f"Unsafe exported term leaked: {term!r}",
                )
            self.assertIn("transiently parses non-validation rows", md_text.lower())
            self.assertNotIn("vam systems", j_text.lower())
            self.assertNotIn("vam systems", md_text.lower())
            self.assertNotIn("bahrain", j_text.lower())
            self.assertNotIn("bahrain", md_text.lower())


if __name__ == "__main__":
    unittest.main()
