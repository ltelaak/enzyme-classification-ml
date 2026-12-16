# Implementation notes

Details where the code in this repository differs from the
project report, or where a stored artifact needs context. None of this
affects the Task 1, 2 and 3 scores in the README, which were
re-measured from the shipped checkpoints; Price-149 is quoted
from the report and was not re-measured.

## Task 2 model selection

- The selected 128–256–7 network matches the parameters of
  Optuna trial 218 in the Luis trial database. Optuna records
  that trial as failed, so the parameters were taken from the
  trial export rather than from a completed Optuna run.
- Cross-validation used a learning rate of 0.0104079. The final
  AdamW configuration records 0.001.
- The implementation keeps a sigmoid on the output layer. The
  report describes a linear output.

## Task 1 feature comparison

An older random forest grid-search export records a higher MCC
than the final neural network
(`results/feature_comparison/gridsearch_model_comparison/prott5/prott5_rf.tsv`).
The split behind that export could not be reconstructed, so the
two numbers are not comparable. `results/baselines/` explains
which comparisons hold.

## PCA transforms

The Task 1 PCA was reconstructed from matching raw and
projected training embeddings. The original Task 2 PCA was
recovered from the stored artifacts.

## Datasets

Training data is preserved privately and is not part of this
repository, so training cannot be re-run from a fresh clone.
Inference from the shipped checkpoints works without it.
