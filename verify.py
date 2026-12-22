from pathlib import Path
from sys import argv

import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parent
    results = (Path(argv[1]) if len(argv) > 1 else root / "Reproduced_Outputs") / "statistics"
    for filename in ("meta_summary.csv", "leave_one_out.csv"):
        expected = pd.read_csv(root / "expected" / filename)
        actual = pd.read_csv(results / filename)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-6, atol=1e-8)
        print(f"{filename}: all {len(expected)} rows agree with archived results.")

    binary = pd.read_csv(results / "binary_risk_ratios.csv")
    assert len(binary) == 54 and binary["record_id"].is_unique
    assert (binary["rr_low"] <= binary["rr"]).all() and (binary["rr"] <= binary["rr_high"]).all()
    assert not binary["include_in_pooled_meta"].any()
    print("binary_risk_ratios.csv: 54 distinct comparisons with ordered confidence intervals.")


if __name__ == "__main__":
    main()
