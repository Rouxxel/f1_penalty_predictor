#!/usr/bin/env python3
"""Run the full FIA penalty predictor pipeline from the project root.

Bare ``python main.py`` prints help and exits without running anything.
Pass ``--run`` to execute, or ``--dry-run`` to preview the plan only.
If a phase already completed, you are prompted ``Run it again? [Y/N]``.
Answering N (or just Enter) skips that phase. In a non-interactive shell
(script, IDE run button, CI) the phase is skipped without asking.
Use ``--force`` to skip prompts and always re-run.

Without ``--season``, the seasons come from ``inputs.seasons`` in
``configs/xgboost.yaml`` (every configured year, not just one).

Refresh one season's dataset after new races (no training):

    # Downloads only PDFs not yet on disk, then parse -> build -> enrich -> validate.
    # The dataset phase counts as "already ran" when processed_{season}.csv exists,
    # so --force is needed or the phase is skipped and nothing is downloaded.
    python main.py --run --dataset-only --season 2026 --force

    # Preview first: expect phases ["dataset"], seasons [2026]
    python main.py --dry-run --dataset-only --season 2026

    # Optional: rebuild data/processed/incidents.parquet (input of V2 and
    # normative) from the refreshed CSVs, without training anything.
    # main.py cannot do this alone: --only v1 also trains and evaluates.
    python -m fia_ml.training.run_training --config configs/xgboost.yaml --stage prepare

    Only the download is incremental: parse, build, enrich and validate
    redo the whole season and overwrite its CSVs. If
    data/raw/fia/{season}/download_failures.json exists, download first
    retries those failures and only crawls the FIA pages for new events
    while some failures remain; delete the file to force a full crawl.

Examples:

    # See the plan without running anything
    python main.py --dry-run

    # Full run (downloads PDFs from FIA — slow, may hit WAF)
    python main.py --run

    # Recommended when PDFs already exist under data/raw/fia/
    python main.py --run --skip-download

    # Re-train everything after new seasons (no prompts)
    python main.py --run --skip-download --force

    # Single phase (prerequisites checked before run)
    python main.py --run --only v1
    python main.py --run --only v2
    python main.py --run --only nlp --no-fusion

    # Multi-phase from a midpoint onward (--from runs this phase + all later)
    python main.py --run --from v1              # v1 -> v2 -> nlp -> normative
    python main.py --run --dataset-only
    python main.py --run --skip-v2 --skip-nlp   # dataset + v1 + normative only

    # One season through the orchestrator (includes download unless --skip-download)
    python main.py --run --season 2020
    python main.py --run --season 2019 --season 2025 --skip-download

Dataset CLI (download / build CSVs for a season — see dataset/scripts/README.md):

    # Download FIA PDFs only
    python dataset/scripts/run_pipeline.py --stage download --season 2020

    # Full dataset pipeline for one season
    python dataset/scripts/run_pipeline.py --stage all --season 2020

    # Multiple seasons
    python dataset/scripts/run_pipeline.py --stage all --season 2019 --season 2025

    # PDFs already under data/raw/fia/{season}/ — skip download
    python dataset/scripts/run_pipeline.py --stage parse --season 2020
    python dataset/scripts/run_pipeline.py --stage build --season 2020
    python dataset/scripts/run_pipeline.py --stage enrich --season 2020
    python dataset/scripts/run_pipeline.py --stage validate --season 2020

Recommended Phase order:

    dataset -> V1 tabular -> V2 tabular -> NLP -> normative

Prerequisites (dataset assumed for all downstream phases):

    - V1: ``dataset/csv/processed_{season}.csv`` per configured season
    - V2: ``data/processed/incidents.parquet`` (V1 prepare)
    - NLP: ``processed_{season}.csv``, interim JSON under
      ``data/interim/extracted_documents/{season}/``; fusion also needs
      ``ml_models/xgboost/predictions_val.json`` (V1) — use ``--no-fusion`` to skip
    - normative: ``data/processed/incidents.parquet`` only (not NLP); uses V1
      predictions when present, but they are optional

Prerequisite map::

    dataset
      │
      ├── v1  ← processed_{season}.csv
      │     ├── v2  ← incidents.parquet
      │     └── normative  ← incidents.parquet (V1 preds optional)
      └── nlp  ← processed CSV + interim JSON
            └── fusion ──► v1  ← predictions_val.json (--no-fusion skips)

Implementation: ``src/fia_ml/orchestration/run_all.py``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

os.environ.setdefault("USE_TF", "0")

# Must follow the sys.path / USE_TF setup above, so it cannot sit at the top of the module.
from fia_ml.orchestration.run_all import main  # pylint: disable=wrong-import-position

if __name__ == "__main__":
    raise SystemExit(main())
