# Baseline kidney function and outcomes during systemic therapy for advanced RCC

This repository contains the Python scripts and aggregate study-level inputs used for the survival meta-analysis and the study-specific binary comparisons. No participant-level data are included.

## Environment and commands

The checked environment used Python 3.14.6 with the versions listed in `requirements.txt`. From this directory:

```text
python -m pip install -r requirements.txt
python 05_Code/meta_analysis.py
python 05_Code/binary_risk_ratios.py
python verify.py
```

The scripts write results to `Reproduced_Outputs/statistics/`. Set `RCC_META_OUTPUT_DIR` to use another output directory.

## Inputs

- `04_Source_Data/locked_hr_data.csv`: adjusted study-level hazard ratios, confidence intervals, sample sizes, and analysis roles.
- `04_Source_Data/binary_meta_input.csv`: 54 study-specific binary comparisons with event counts and denominators. These comparisons were not pooled.

The survival script fits REML random-effects models with modified Hartung–Knapp intervals, conventional Hartung–Knapp and normal-theory sensitivity intervals, leave-one-out analyses, and the prespecified study-replacement and threshold sensitivity models. The binary script calculates study-specific risk ratios and Katz log-Wald 95% confidence intervals. A 0.5 correction is added to all four cells when a comparison contains a zero event count; none of the supplied comparisons required this correction.

## Outputs and checks

- `meta_summary.csv`: pooled estimates and sensitivity models.
- `leave_one_out.csv`: one-study-omitted estimates.
- `model_members.csv`: study membership for each model.
- `binary_risk_ratios.csv`: risk ratios calculated from the supplied counts.
- `expected/`: archived pooled and leave-one-out results used by `verify.py`.

The expected primary estimates are an OS HR of 0.975534 (95% CI 0.785372–1.211740; five cohorts) and a PFS HR of 1.072155 (95% CI 0.752757–1.527073; three cohorts).

The package begins with extracted aggregate data. It does not repeat searching, screening, data extraction, risk-of-bias or GRADE assessment, or Word and figure layout.
