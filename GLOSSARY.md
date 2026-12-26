# ComputeTrace

ComputeTrace studies how much pretraining exposure can be inferred from a language-model checkpoint and how those estimates transfer across training regimes.

## Language

**Training token positions**

The cumulative number of token positions processed during pretraining up to a checkpoint. Repeated presentations count each time.

_Avoid_ dataset size, unique tokens.

**Training trajectory**

The ordered checkpoints from one training run. Checkpoints on the same trajectory share the training history that precedes them.

**Training lineage**

The sequence of training stages that contributed to a checkpoint, including any inherited weights from earlier stages. A lineage can include a change in model size.

**Reference token count**

The recorded or reconstructed number of training token positions associated with a checkpoint. It can be used to fit an estimator on calibration examples and to score it on held-out examples.

_Avoid_ compute ground truth.

**Calibration set**

The labelled checkpoints available for fitting an estimator. For cross-family transfer, the family under evaluation is outside this set.

**Cross-family transfer**

Estimation on checkpoints from a family absent from calibration. Architecture, tokenizer, corpus and training schedule can vary together across families.

**Training FLOP proxy**

An approximate operation count derived from model size and training token positions. The pilot uses `6 × N × D` for a fixed-size trajectory, where `N` is the parameter count and `D` is the training token count.

_Avoid_ measured FLOPs, GPU hours, energy use.
