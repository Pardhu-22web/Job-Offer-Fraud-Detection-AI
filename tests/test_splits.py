"""
Unit tests for Phase 5.1 group-aware train/validation/test splitting.

Tests:
- Zero `dup_group_id` leakage across train, validation, and test splits
- Leakage validator catches intentionally leaked groups
- Full row/label/group preservation (zero dropped or duplicated job_ids)
- All mixed-label groups stay wholly inside one split
- Exact reproducibility with fixed random seed (and row-order invariance)
- Validation on the real Phase 4 normalized dataset (if present locally)
"""

import unittest

import pandas as pd

from src.data.create_splits import (
    NORMALIZED_DATA_PATH,
    N_SPLITS,
    RANDOM_STATE,
    create_group_aware_splits,
    validate_no_group_leakage,
)


def _make_synthetic_grouped_df() -> pd.DataFrame:
    """Create a small imbalanced grouped dataset with one mixed-label group."""
    rows = []
    jid = 1
    # 14 pure-legit groups of size 2..3
    for g in range(1, 15):
        size = 2 if g % 2 == 0 else 3
        for _ in range(size):
            rows.append(
                {
                    "job_id": jid,
                    "dup_group_id": f"LEG_{g:02d}",
                    "label": 0,
                    "group_has_label_conflict": False,
                }
            )
            jid += 1
    # 7 pure-suspicious groups of size 2
    for g in range(1, 8):
        for _ in range(2):
            rows.append(
                {
                    "job_id": jid,
                    "dup_group_id": f"SUS_{g:02d}",
                    "label": 1,
                    "group_has_label_conflict": False,
                }
            )
            jid += 1
    # 1 mixed-label group of size 4 (2 legit, 2 suspicious)
    for lbl in (0, 0, 1, 1):
        rows.append(
            {
                "job_id": jid,
                "dup_group_id": "MIX_01",
                "label": lbl,
                "group_has_label_conflict": True,
            }
        )
        jid += 1
    return pd.DataFrame(rows)


class TestGroupAwareSplits(unittest.TestCase):
    def test_synthetic_no_leakage_and_mixed_group_kept_together(self) -> None:
        df = _make_synthetic_grouped_df()
        out = create_group_aware_splits(df, n_splits=7, random_state=42)

        self.assertEqual(len(out), len(df))
        self.assertEqual(set(out["job_id"]), set(df["job_id"]))
        self.assertEqual(out["label"].sum(), df["label"].sum())
        self.assertEqual(set(out["split"].unique()), {"train", "validation", "test"})

        # Mixed-label group must land in exactly ONE split.
        mix_splits = out.loc[out["dup_group_id"] == "MIX_01", "split"].unique()
        self.assertEqual(len(mix_splits), 1)
        validate_no_group_leakage(out)

    def test_reproducibility_and_row_order_invariance(self) -> None:
        df = _make_synthetic_grouped_df()
        shuffled = df.sample(frac=1.0, random_state=99).reset_index(drop=True)

        run1 = create_group_aware_splits(df, n_splits=7, random_state=RANDOM_STATE)
        run2 = create_group_aware_splits(df, n_splits=7, random_state=RANDOM_STATE)
        run_shuffled = create_group_aware_splits(shuffled, n_splits=7, random_state=RANDOM_STATE)

        pd.testing.assert_frame_equal(run1, run2)
        pd.testing.assert_frame_equal(run1, run_shuffled)

    def test_leakage_validator_detects_shared_group(self) -> None:
        leaked = pd.DataFrame(
            {
                "job_id": [1, 2, 3],
                "dup_group_id": ["G1", "G1", "G2"],
                "label": [0, 0, 1],
                "split": ["train", "test", "validation"],
            }
        )
        with self.assertRaises(AssertionError):
            validate_no_group_leakage(leaked)

    def test_real_dataset_split_integrity(self) -> None:
        if not NORMALIZED_DATA_PATH.exists():
            self.skipTest("Normalized dataset not present locally.")
        df = pd.read_csv(NORMALIZED_DATA_PATH)
        out = create_group_aware_splits(df, n_splits=N_SPLITS, random_state=RANDOM_STATE)

        # Full row, ID, group, and label preservation.
        self.assertEqual(len(out), 15_872)
        self.assertEqual(out["job_id"].nunique(), 15_872)
        self.assertEqual(out["dup_group_id"].nunique(), 11_569)
        self.assertEqual(int((out["label"] == 0).sum()), 15_159)
        self.assertEqual(int((out["label"] == 1).sum()), 713)

        # Zero leakage across all splits.
        validate_no_group_leakage(out)

        # All 6 mixed-label groups (27 rows) kept intact, each wholly in one split.
        conflicts = out[out["group_has_label_conflict"]]
        self.assertEqual(len(conflicts), 27)
        self.assertEqual(conflicts["dup_group_id"].nunique(), 6)
        for gid, grp in conflicts.groupby("dup_group_id"):
            self.assertEqual(grp["split"].nunique(), 1, f"Mixed group {gid} was split!")

        # Reproducible second call produces identical assignments.
        out2 = create_group_aware_splits(df, n_splits=N_SPLITS, random_state=RANDOM_STATE)
        pd.testing.assert_frame_equal(out, out2)

    def test_invalid_inputs_raise(self) -> None:
        df = _make_synthetic_grouped_df()
        with self.assertRaises(ValueError):
            create_group_aware_splits(df, n_splits=2)
        with self.assertRaises(ValueError):
            create_group_aware_splits(df, test_fold=0, val_fold=0)
        dup_id_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            create_group_aware_splits(dup_id_df)


if __name__ == "__main__":
    unittest.main()
