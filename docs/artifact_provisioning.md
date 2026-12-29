# Model Artifact Provisioning Contract

## Purpose

The trained runtime model binaries are intentionally excluded from Git (`.gitignore`):

- `models/baselines/logreg_balanced.joblib`
- `models/baselines/linear_svc_balanced.joblib`

Their expected integrity anchor is committed in Git at:

- `models/baselines/manifest.json`

## Trust Boundary

The committed `models/baselines/manifest.json` is the **integrity trust anchor** for runtime loading.

- At load time, `src/inference/ml_predictor.py` rejects symlinks, enforces directory confinement and regular-file checks, strictly validates the manifest schema, verifies exact byte size and SHA-256 digest from a single read buffer, and only then deserializes verified bytes via `joblib.load(io.BytesIO(...))`.
- **Important limitation:** SHA-256 verification does **not** protect against an attacker who can modify *both* `manifest.json` and the `.joblib` files (or substitute code in the repository/container).
- Therefore, production deployments must supply **both** the application/manifest and the model artifacts through a **trusted, access-controlled release or deployment process** and mount them read-only to the non-root runtime user.

## Required Files

Supply the exact approved baseline binaries at:

| Path | Size (bytes) | SHA-256 |
|---|---:|---|
| `models/baselines/logreg_balanced.joblib` | `2071433` | `88cfd9f97ddf5879ee11ee0fb43eb777343396d7b44f78942efda2b1d5f2e82d` |
| `models/baselines/linear_svc_balanced.joblib` | `2271337` | `4bd96bec4b8f601d2c5c3d6b6ef896168583c07a39eb179bed33de102c01d415` |

Both files must be regular files (not symlinks) located directly inside `models/baselines/`.

## Informational Runtime Versions

The `verified_runtime_versions` field in `manifest.json` records the **verified runtime environment observations** used to load and validate the approved baseline artifacts (`python 3.14.2`, `scikit-learn 1.10.0`, `joblib 1.6.0`, `numpy 2.5.5`). It is informational only:

- It does **not** claim to record original training-time package versions (which are not recorded in `reports/phase5_2_baseline_metrics.json`).
- Runtime startup does **not** perform automatic version-equality rejection based on those strings.
- After any future Python, `scikit-learn`, `joblib`, or `numpy` upgrade, re-verify model loading, output parity, and tests before updating `requirements-runtime.txt` and `manifest.json`.

## Provisioning & Failure Semantics

1. Obtain the two approved `.joblib` files from your trusted local build or operator-managed artifact store and place them at `models/baselines/`. (No specific cloud provider, URL, or credential scheme is assumed by this repository.)
2. Verify checksums prior to packaging or deployment against `models/baselines/manifest.json`.
   - Any missing file, symlink, path escape, invalid manifest, size mismatch, or SHA-256 mismatch **fails closed before `joblib.load()` is ever called**.
3. For production deployments, set `FAIL_ON_DEGRADED_STARTUP=true` so a missing, corrupted, or unverified model aborts startup instead of serving degraded responses.
4. For container builds and Docker Compose production deployment, follow [deployment.md](./deployment.md) (mounts `models/baselines/*.joblib` read-only while keeping `manifest.json` read-only inside the image and setting `FAIL_ON_DEGRADED_STARTUP=true`).
