from __future__ import annotations

import numpy as np
import pandas as pd

from project_paths import resolve_project_paths


def risk_ratio_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Recompute every displayed binary RR directly from its 2x2 counts."""
    result = frame.copy()
    count_cols = ["event_exposed", "n_exposed", "event_reference", "n_reference"]
    if result[count_cols].isna().any().any():
        raise ValueError("Binary source data contain missing 2x2 counts")
    for column in count_cols:
        result[column] = result[column].astype(float)
    if (
        (result[["event_exposed", "event_reference"]] < 0).any().any()
        or (result[["n_exposed", "n_reference"]] <= 0).any().any()
        or (result["event_exposed"] > result["n_exposed"]).any()
        or (result["event_reference"] > result["n_reference"]).any()
    ):
        raise ValueError("Binary source data contain events exceeding denominators")
    zero_event = (result[["event_exposed", "event_reference"]] == 0).any(axis=1)
    for column in count_cols:
        result[f"{column}_adjusted"] = result[column] + np.where(zero_event, 0.5, 0.0)
    result["continuity_correction"] = np.where(zero_event, "0.5 added to all four cells", "none")
    result["rr"] = (
        (result["event_exposed_adjusted"] / result["n_exposed_adjusted"])
        / (result["event_reference_adjusted"] / result["n_reference_adjusted"])
    )
    se = np.sqrt(
        1 / result["event_exposed_adjusted"]
        - 1 / result["n_exposed_adjusted"]
        + 1 / result["event_reference_adjusted"]
        - 1 / result["n_reference_adjusted"]
    )
    result["rr_low"] = np.exp(np.log(result["rr"]) - 1.95996398454 * se)
    result["rr_high"] = np.exp(np.log(result["rr"]) + 1.95996398454 * se)
    return result


def main() -> None:
    paths = resolve_project_paths(__file__)
    source = pd.read_csv(paths.data_dir / "binary_meta_input.csv")
    if len(source) != 54 or not source["record_id"].is_unique or source["include_in_pooled_meta"].any():
        raise ValueError("Expected 54 distinct, unpooled study-level comparisons")
    result = risk_ratio_frame(source)
    destination = paths.output_dir / "statistics"
    destination.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination / "binary_risk_ratios.csv", index=False, float_format="%.10g")
    print(f"Wrote {len(result)} study-level risk ratios to {destination}")


if __name__ == "__main__":
    main()
