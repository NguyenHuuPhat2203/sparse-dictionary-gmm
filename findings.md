# Research Findings

## Research Question

On half-hourly smart-meter data of ~5,500 London households (Low Carbon London, 2013), does
describing each day as a sparse non-negative combination of learned "activity atoms" make
household behaviour mining better than mining raw load curves: GMM segmentation vs k-means,
classification of the ACORN socio-economic group, and association rules between activities and
context?

## Current Understanding

Bootstrap in progress; no experimental results yet.

## Key Results

None yet.

## Patterns and Insights

None yet.

## Lessons and Constraints

- Raw LCL data (block 0 inspection): energy is a string column with "Null" readings and trailing
  spaces; ~1 off-grid timestamp per household (seconds != 0); timestamps are GMT (clock-change days
  still have 48 readings); partial first/last days. The Kaggle `hhblock_dataset` is already pivoted
  and drops partial days, so it hides the cleaning problem; use `halfhourly_dataset`.
- Households are ordered by ACORN letter across blocks (Affluent in blocks 0-43, Comfortable 43-74,
  Adversity 74-110): any block subset must be spread over the range, or use all blocks.
- Carried over from the earlier image study in this repo: a GMM on sparse codes with sklearn's
  absolute `reg_covar=1e-6` can collapse onto exact-zero coordinates; check component variances.
- No Docker; pure Python.

## Open Questions

- How many atoms / how sparse should a day be to stay interpretable?
- Does behaviour (shape) add information about ACORN beyond the consumption level?

## Optimization Trajectory

No runs yet.
