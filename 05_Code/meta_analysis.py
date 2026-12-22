from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, norm, t

from project_paths import resolve_project_paths


PATHS = resolve_project_paths(__file__)
DATA_PATH = PATHS.data_dir / "locked_hr_data.csv"
OUTDIR = PATHS.output_dir / "statistics"
OUTDIR.mkdir(parents=True, exist_ok=True)


@dataclass
class MetaResult:
    model_id: str
    estimator: str
    interval_method: str
    k: int
    n_total: int
    pooled_log_effect: float
    pooled_effect: float
    ci_low: float
    ci_high: float
    p_value: float
    tau2: float
    tau: float
    q: float
    q_df: int
    q_p_value: float
    i2_percent: float
    hk_scale_untruncated: float
    hk_scale_used: float
    prediction_low: float | None
    prediction_high: float | None
    prediction_df: int | None
    prediction_warning: str


def _prepare(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    y = np.log(frame["estimate"].to_numpy(dtype=float))
    lower = np.log(frame["ci_low"].to_numpy(dtype=float))
    upper = np.log(frame["ci_high"].to_numpy(dtype=float))
    se = (upper - lower) / (2 * norm.ppf(0.975))
    return y, se**2


def _reml_tau2(y: np.ndarray, v: np.ndarray) -> float:
    """Intercept-only REML estimate of between-study variance."""

    def restricted_nll(tau2: float) -> float:
        w = 1.0 / (v + tau2)
        mu = float(np.sum(w * y) / np.sum(w))
        return 0.5 * (
            float(np.sum(np.log(v + tau2)))
            + math.log(float(np.sum(w)))
            + float(np.sum(w * (y - mu) ** 2))
        )

    upper = max(1.0, 10.0 * float(np.var(y, ddof=1)) if len(y) > 1 else 1.0)
    fit = minimize_scalar(
        restricted_nll,
        bounds=(0.0, upper),
        method="bounded",
        options={"xatol": 1e-14, "maxiter": 10000},
    )
    candidate = max(0.0, float(fit.x))
    if restricted_nll(0.0) <= restricted_nll(candidate) + 1e-12:
        return 0.0
    return candidate


def _dl_tau2(y: np.ndarray, v: np.ndarray) -> float:
    w = 1.0 / v
    mu = float(np.sum(w * y) / np.sum(w))
    q = float(np.sum(w * (y - mu) ** 2))
    c = float(np.sum(w) - np.sum(w**2) / np.sum(w))
    return max(0.0, (q - (len(y) - 1)) / c) if c > 0 else 0.0


def _heterogeneity(y: np.ndarray, v: np.ndarray) -> tuple[float, int, float, float]:
    w = 1.0 / v
    mu = float(np.sum(w * y) / np.sum(w))
    q = float(np.sum(w * (y - mu) ** 2))
    df = len(y) - 1
    p = float(chi2.sf(q, df)) if df > 0 else float("nan")
    i2 = max(0.0, (q - df) / q) * 100.0 if q > 0 and df > 0 else 0.0
    return q, df, p, i2


def fit_meta(
    frame: pd.DataFrame,
    model_id: str,
    estimator: str = "REML",
    interval_method: str = "modified Hartung-Knapp",
) -> MetaResult:
    if len(frame) < 2:
        raise ValueError(f"{model_id}: at least two independent studies are required")
    if frame["study_family_id"].duplicated().any():
        dup = frame.loc[frame["study_family_id"].duplicated(), "study_family_id"].tolist()
        raise ValueError(f"{model_id}: duplicated study family/families: {dup}")

    y, v = _prepare(frame)
    tau2 = _reml_tau2(y, v) if estimator == "REML" else _dl_tau2(y, v)
    w = 1.0 / (v + tau2)
    mu = float(np.sum(w * y) / np.sum(w))
    k = len(y)
    q_re = float(np.sum(w * (y - mu) ** 2))
    hk_scale = q_re / (k - 1)

    if interval_method == "modified Hartung-Knapp":
        scale_used = max(1.0, hk_scale)
        critical = float(t.ppf(0.975, k - 1))
        se_mu = math.sqrt(scale_used / float(np.sum(w)))
        p_value = float(2 * t.sf(abs(mu / se_mu), k - 1))
    elif interval_method == "Hartung-Knapp":
        scale_used = hk_scale
        critical = float(t.ppf(0.975, k - 1))
        se_mu = math.sqrt(scale_used / float(np.sum(w)))
        p_value = float(2 * t.sf(abs(mu / se_mu), k - 1))
    elif interval_method == "normal":
        scale_used = 1.0
        critical = float(norm.ppf(0.975))
        se_mu = math.sqrt(1.0 / float(np.sum(w)))
        p_value = float(2 * norm.sf(abs(mu / se_mu)))
    else:
        raise ValueError(f"Unknown interval method: {interval_method}")

    ci_low = math.exp(mu - critical * se_mu)
    ci_high = math.exp(mu + critical * se_mu)
    q, q_df, q_p, i2 = _heterogeneity(y, v)

    prediction_low: float | None = None
    prediction_high: float | None = None
    prediction_df: int | None = None
    prediction_warning = ""
    if k >= 3:
        prediction_df = k - 2
        prediction_critical = float(t.ppf(0.975, prediction_df))
        prediction_se = math.sqrt(tau2 + se_mu**2)
        prediction_low = math.exp(mu - prediction_critical * prediction_se)
        prediction_high = math.exp(mu + prediction_critical * prediction_se)
        if k == 3:
            prediction_warning = "Prediction interval is highly unstable with k=3 (df=1)."
    else:
        prediction_warning = "Prediction interval not calculated with fewer than three studies."

    return MetaResult(
        model_id=model_id,
        estimator=estimator,
        interval_method=interval_method,
        k=k,
        n_total=int(frame["n_total"].sum()),
        pooled_log_effect=mu,
        pooled_effect=math.exp(mu),
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        tau2=tau2,
        tau=math.sqrt(tau2),
        q=q,
        q_df=q_df,
        q_p_value=q_p,
        i2_percent=i2,
        hk_scale_untruncated=hk_scale,
        hk_scale_used=scale_used,
        prediction_low=prediction_low,
        prediction_high=prediction_high,
        prediction_df=prediction_df,
        prediction_warning=prediction_warning,
    )


def select_models(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    below60_primary = data.query("domain == 'moderate' and analysis_role == 'primary'")
    os_primary = below60_primary.query("outcome == 'OS'").copy()
    pfs_primary = below60_primary.query("outcome == 'PFS'").copy()
    navani = data.query("analysis_role == 'conference_abstract_sensitivity' and outcome == 'OS'")
    nakane = data.query("analysis_role == 'family_replacement_sensitivity' and outcome == 'OS'")

    os_replace = pd.concat(
        [os_primary.query("study_id != 'Fujita2025'"), nakane], ignore_index=True
    )
    return {
        "below60_OS_primary": os_primary,
        "below60_PFS_primary": pfs_primary,
        "below60_OS_plus_Navani_abstract": pd.concat([os_primary, navani], ignore_index=True),
        "below60_OS_without_Fujita": os_primary.query("study_id != 'Fujita2025'").copy(),
        "below60_PFS_without_Fujita": pfs_primary.query("study_id != 'Fujita2025'").copy(),
        # Sensitivity analysis excluding primary OS reports at high overall risk of bias.
        "below60_OS_excluding_high_QUIPS": os_primary.query(
            "study_id in ['Macfarlane2012', 'Nouhaud2015', 'Fujita2025']"
        ).copy(),
        "below60_OS_replace_Fujita_with_Nakane": os_replace,
        "below60_OS_intermediate_category_only": os_primary.query(
            "study_id in ['Poprach2015', 'Fujita2025']"
        ).copy(),
        "below60_PFS_intermediate_category_only": pfs_primary.query(
            "study_id in ['Poprach2015', 'Fujita2025']"
        ).copy(),
    }


def integrity_checks(data: pd.DataFrame) -> pd.DataFrame:
    checks: list[dict[str, object]] = []
    for row in data.itertuples(index=False):
        positive = row.estimate > 0 and row.ci_low > 0 and row.ci_high > 0
        ordered = row.ci_low <= row.estimate <= row.ci_high
        checks.append(
            {
                "study_id": row.study_id,
                "outcome": row.outcome,
                "positive_values": positive,
                "estimate_inside_ci": ordered,
                "pass": positive and ordered,
            }
        )
    result = pd.DataFrame(checks)
    if not result["pass"].all():
        raise ValueError("Locked data failed effect-size integrity checks")
    return result


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    integrity = integrity_checks(data)
    integrity.to_csv(OUTDIR / "effect_integrity_checks.csv", index=False)

    models = select_models(data)
    primary_ids = {"below60_OS_primary", "below60_PFS_primary"}
    results: list[MetaResult] = []
    member_rows: list[dict[str, object]] = []

    for model_id, frame in models.items():
        for row in frame.itertuples(index=False):
            member_rows.append(
                {
                    "model_id": model_id,
                    "study_id": row.study_id,
                    "study_family_id": row.study_family_id,
                    "outcome": row.outcome,
                    "estimate": row.estimate,
                    "ci_low": row.ci_low,
                    "ci_high": row.ci_high,
                }
            )
        results.append(fit_meta(frame, model_id))
        if model_id in primary_ids:
            results.append(
                fit_meta(
                    frame,
                    f"{model_id}__conventional_HK",
                    estimator="REML",
                    interval_method="Hartung-Knapp",
                )
            )
            results.append(
                fit_meta(
                    frame,
                    f"{model_id}__normal_REML",
                    estimator="REML",
                    interval_method="normal",
                )
            )
            results.append(
                fit_meta(
                    frame,
                    f"{model_id}__DL_mHK",
                    estimator="DL",
                    interval_method="modified Hartung-Knapp",
                )
            )

    leave_one_out: list[dict[str, object]] = []
    for model_id in sorted(primary_ids):
        frame = models[model_id]
        for omitted in frame["study_id"]:
            reduced = frame.query("study_id != @omitted").copy()
            result = fit_meta(reduced, f"{model_id}__omit_{omitted}")
            record = asdict(result)
            record["parent_model"] = model_id
            record["omitted_study"] = omitted
            leave_one_out.append(record)

    result_frame = pd.DataFrame([asdict(item) for item in results])
    result_frame.to_csv(OUTDIR / "meta_summary.csv", index=False, float_format="%.10g")
    pd.DataFrame(member_rows).to_csv(OUTDIR / "model_members.csv", index=False)
    leave_one_out_frame = pd.DataFrame(leave_one_out)
    leave_one_out_frame.to_csv(
        OUTDIR / "leave_one_out.csv", index=False, float_format="%.10g"
    )

    # Export source tables for the figures from the fitted models.
    data.loc[data["analysis_role"].eq("primary")].to_csv(
        OUTDIR / "Figure_2a_b_primary_HRs.csv", index=False
    )
    result_frame.loc[result_frame["model_id"].str.startswith("below60_")].to_csv(
        OUTDIR / "Figure_2c_meta_models.csv", index=False, float_format="%.10g"
    )
    data.loc[
        data["analysis_role"].isin(["unpooled_severity", "external_validity"])
    ].to_csv(OUTDIR / "Figure_3_unpooled_HRs.csv", index=False)

    inference_labels = {
        "below60_OS_primary": "REML + modified Hartung-Knapp",
        "below60_OS_primary__conventional_HK": "REML + conventional Hartung-Knapp",
        "below60_OS_primary__normal_REML": "REML + normal-theory interval",
        "below60_OS_primary__DL_mHK": "DerSimonian-Laird + modified HK",
        "below60_PFS_primary": "REML + modified Hartung-Knapp",
        "below60_PFS_primary__conventional_HK": "REML + conventional Hartung-Knapp",
        "below60_PFS_primary__normal_REML": "REML + normal-theory interval",
        "below60_PFS_primary__DL_mHK": "DerSimonian-Laird + modified HK",
    }
    inference = result_frame.loc[result_frame["model_id"].isin(inference_labels)].copy()
    inference["analysis_label"] = inference["model_id"].map(inference_labels)
    inference["outcome"] = inference["model_id"].str.extract(r"below60_(OS|PFS)")
    inference.to_csv(
        OUTDIR / "Figure_S1_model_sensitivity.csv", index=False, float_format="%.10g"
    )

    leave_one_out_figure = leave_one_out_frame.copy()
    leave_one_out_figure["analysis_label"] = (
        "Omit "
        + leave_one_out_figure["omitted_study"].str.replace(
            r"(?<=[A-Za-z])(\d{4})$", r" \1", regex=True
        )
    )
    leave_one_out_figure["outcome"] = leave_one_out_figure["parent_model"].str.extract(
        r"below60_(OS|PFS)"
    )
    leave_one_out_figure.to_csv(
        OUTDIR / "Figure_S2_leave_one_out.csv", index=False, float_format="%.10g"
    )

    manifest = {
        "review_version": "1.0",
        "search_cutoff": "2026-07-25",
        "protocol_registration": "CRD420261460887",
        "included_reports": 23,
        "independent_study_families": 17,
        "locked_adjusted_effects": len(data),
        "eligibility_change": (
            "Chen 2026 excluded because locally advanced, unresectable, or metastatic "
            "RCC was not confirmed or verifiably separable in its diagnosis-code subgroup."
        ),
        "data_file": "locked_hr_data.csv" if PATHS.packaged else str(DATA_PATH),
        "packaged_execution": PATHS.packaged,
        "output_directory": "statistics" if PATHS.packaged else str(OUTDIR),
        "effect_scale": "hazard ratio; worse kidney function versus reference kidney function",
        "primary_estimator": "REML",
        "primary_interval": "modified Hartung-Knapp t interval",
        "prediction_interval": "t distribution with k-2 degrees of freedom",
        "publication_bias_testing": "Not performed because every pool contains fewer than 10 studies.",
        "models": {name: frame["study_id"].tolist() for name, frame in models.items()},
    }
    (OUTDIR / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    display_cols = [
        "model_id",
        "k",
        "pooled_effect",
        "ci_low",
        "ci_high",
        "p_value",
        "tau2",
        "i2_percent",
        "prediction_low",
        "prediction_high",
    ]
    print(result_frame[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
