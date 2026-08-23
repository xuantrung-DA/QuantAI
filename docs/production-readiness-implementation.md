# Production-readiness implementation

The technical serving path is implemented but deliberately not promoted because
the financial gates failed.

## Completed

- Safe native LightGBM/XGBoost runtime; no pickle/joblib deserialization in the
  API process.
- Research bundle exporter to checksum-addressed native model, metadata and
  candidate registry files.
- Exact parity audit on 756 real OOF rows: maximum absolute difference was 0.0
  for expected return, probability and uncertainty.
- 1,000-prediction native load audit: 0 errors, p50 0.149 ms, p95 0.228 ms,
  p99 0.276 ms and approximately 6,448 predictions/second locally.
- FastAPI active-registry inference, causal `as_of` validation, feature/schema/
  symbol/horizon validation, fail-closed readiness, checksums and request IDs.
- API-key support with constant-time comparison, trusted hosts, CORS, request
  size limit, rate limiting, structured audit fields and no broker endpoint.
- Frontend API-status integration while all fixture performance remains labeled
  `SIMULATED`.
- Exact 17-package serving lock, non-root Dockerfile and GitHub Actions contracts
  for Python, frontend and image build.

## Deliberate blockers

- The exported native artifact remains `status: candidate`; no
  `active_registry.json` was created.
- `/v1/predict` remains disabled in checked-in configuration.
- Docker image execution could not be locally verified because Docker Desktop /
  the Linux engine is not installed/running on the workstation; CI build config
  is present but has not run in this non-git workspace.
- No final holdout, paper broker or live broker was opened.

Evidence:

- `reports/serving/native_parity.json`
- `reports/serving/load_audit.json`
- `artifacts/serving/candidates/lightgbm-h20-time054-asset000/`
- `.github/workflows/ci.yml`
- `requirements-serving.lock`
