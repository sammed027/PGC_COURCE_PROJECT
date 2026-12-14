"""Validated CSV loading and experiment telemetry helpers."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence
import pandas as pd

from backend.config import RESULTS_DIR


@dataclass
class CsvLoadResult:
    """Result of loading and validating an experiment CSV."""

    df: Optional[pd.DataFrame]
    filename: str
    path: Path
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.df is not None and not self.df.empty and not self.error


# Primary filenames produced by backend/experiments/runner.py plus supported aliases
CSV_CANDIDATES: dict[str, tuple[str, ...]] = {
    "exp_a_summary": ("exp_a_fairness_stress_summary.csv", "fairness_stress_results.csv", "fair_scheduling_comparison.csv"),
    "exp_a_dispatches": ("exp_a_fairness_stress_dispatches.csv",),
    "exp_a_raw": ("exp_a_fairness_stress_raw.csv",),
    "exp_b_summary": ("exp_b_realistic_arrivals_summary.csv", "realistic_arrival_results.csv"),
    "exp_b_raw": ("exp_b_realistic_arrivals_raw.csv",),
    "exp_c_summary": ("exp_c_sustained_load_summary.csv", "sustained_load_results.csv"),
    "exp_c_raw": ("exp_c_sustained_load_raw.csv",),
    "exp_d_summary": ("exp_d_high_contention_summary.csv", "high_contention_summary.csv"),
    "exp_d_raw": ("exp_d_high_contention_raw.csv", "high_contention_repeated_trials.csv"),
    "exp_e_summary": ("exp_e_seq_async_summary.csv",),
    "exp_e_raw": ("exp_e_seq_async_raw.csv",),
}


def resolve_csv_path(key_or_filename: str) -> Path:
    """Resolve a dataset key or explicit filename to the first existing file in results/."""
    candidates: Sequence[str] = CSV_CANDIDATES.get(key_or_filename, (key_or_filename,))
    for fname in candidates:
        candidate_path = RESULTS_DIR / fname
        if candidate_path.exists():
            return candidate_path
    return RESULTS_DIR / candidates[0]


def load_validated_csv(
    key_or_filename: str,
    required_columns: Optional[Iterable[str]] = None,
) -> CsvLoadResult:
    """Load a CSV from results/ and validate its non-empty status and required columns."""
    path = resolve_csv_path(key_or_filename)
    fname = path.name
    if not path.exists():
        return CsvLoadResult(
            df=None,
            filename=fname,
            path=path,
            error=f"File '{fname}' not found in results/.",
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return CsvLoadResult(df=None, filename=fname, path=path, error=f"File '{fname}' is empty.")
    except Exception as exc:
        return CsvLoadResult(df=None, filename=fname, path=path, error=f"Failed to read '{fname}': {exc}")

    if df.empty:
        return CsvLoadResult(df=None, filename=fname, path=path, error=f"File '{fname}' contains 0 rows.")

    if required_columns:
        missing: List[str] = [c for c in required_columns if c not in df.columns]
        if missing:
            return CsvLoadResult(
                df=None,
                filename=fname,
                path=path,
                error=f"File '{fname}' is missing required column(s): {', '.join(missing)}.",
            )

    return CsvLoadResult(df=df, filename=fname, path=path, error="")
