# Project Rules & Quota-Saving Verification Policy

1. **No Per-Edit Test Loops:** Do NOT run `pytest`, `ruff`, or full pipeline scripts after individual file edits or small fixes.
2. **Milestone-Only Verification:** Only run `ruff check v1_public tests` and `pytest -v tests/` **once** when a complete milestone or feature task is finished and ready for sign-off—never mid-task.
3. **Single-Command Batching:** When a milestone is complete, run linting and tests together in one single command (`ruff check v1_public tests && pytest -v tests/`), not as separate sequential tool calls.
4. **Targeted File Reads:** Only read the specific files needed for the current milestone; do not scan or index `v1_public/data/`, `v1_public/artifacts/`, or large CSV/Parquet files unless explicitly requested.
5. **Explicit Review Before Execution:** Explain the proposed change briefly before modifying code, and wait for user approval before running heavy pipeline or ingestion commands.