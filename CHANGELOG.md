# Changelog

All notable changes to this project are documented here. Dates are the
actual dates changes were made.

## 2026-12-17

Initial public portfolio release of MLOps Drift Monitoring.

### Added
- Schema-validated training, experiment-run recording with data hashing, a versioned local model registry with production promotion, PSI/KS drift detection with a retraining-trigger decision, and FastAPI serving with Prometheus-style metrics, on synthetic data.
- Architecture guide in `docs/architecture.md` (component map, data
  flow, design decisions, limitations).
- `Makefile` with install/test/run targets matching the README
  commands, and an MIT `LICENSE`.
- 21 tests passing, including new degenerate-input coverage for PSI.
