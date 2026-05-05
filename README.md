# Keyword Spotting on Google Speech Commands

This project trains and evaluates keyword spotting models on the Google Speech Commands dataset.
The goal is to compare compact neural architectures under the 12-class competition-style label
space:

`yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`, `unknown`, `silence`.

The project focuses on:

- implementing and comparing three architectures: a ResNet-style CNN baseline, a CNN-RNN hybrid, and a Conformer-style Transformer model;
- investigating important training choices such as model capacity, attention heads, log-Mel features, augmentation, and learning rate;
- handling the difficult `silence` and `unknown` classes using both one-stage and two-stage strategies;
- evaluating every model against the shared 12-class test label space.

Data is expected under `data/train`. Folders outside the 10 command labels are mapped to
`unknown`. Clips from `_background_noise_` are not used as speech examples; they are sampled
into 1 second windows and labeled as `silence`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Train

```bash
python train.py --data-dir data/train --model cnn --epochs 10
```

For a reproducible run, set `--seed`. The same seed, data, code, device, and command should produce the same experiment:

```bash
python train.py --data-dir data/train --strategy unified --model cnn --epochs 10 --seed 1337 --num-workers 6 --output-dir runs/unified-cnn-seed1337
```

Each run writes `run_config.json` with the seed, arguments, device, and PyTorch version.

To run the full experiment grid for seeds `0`, `1`, and `2`:

```bash
python run_experiments.py --epochs 10 --num-workers 6 --output-root runs/experiments
```

This creates 39 runs: one detector per seed, then every model (`cnn`, `cnn-rnn`, `conformer`) through:

- one-stage
- one-stage with confidence calibration
- two-stage using the trained detector
- two-stage with confidence calibration using the trained detector

Two-stage runs use the matching seed's detector checkpoint and filter command-training clips with that detector by default.
The detector is always trained for 10 epochs in the full grid; `--epochs` controls the model runs.

Preview the commands without training:

```bash
python run_experiments.py --dry-run
```

To run one-stage calibrated hyperparameter experiments over learning rates, batch sizes,
weight decays, and seeds:

```bash
python run_hyperparam_experiments.py --num-workers 6 --output-root runs/hyperparams
```

By default this uses 20 epochs, seeds `0`, `1`, `2`, all models, and confidence calibration.
Preview the grid first with:

```bash
python run_hyperparam_experiments.py --dry-run
```

The hyperparameter runner can also sweep architecture settings. Examples:

```bash
python run_hyperparam_experiments.py --models cnn --cnn-base-channels 32 48 --cnn-blocks 3 4 --dry-run
python run_hyperparam_experiments.py --models cnn-rnn --gru-hidden-sizes 64 128 256 --gru-layers 1 2 --dry-run
python run_hyperparam_experiments.py --models conformer --conformer-depths 2 4 6 --conformer-heads 2 4 --conformer-embed-dims 64 128 --dry-run
```

One-stage with confidence calibration. Low-confidence non-silence predictions become `unknown`:

```bash
python train.py --data-dir data/train --strategy unified --model cnn --epochs 10 --calibrate-confidence --num-workers 6 --output-dir runs/unified-cnn-calibrated
```

One-stage with a manual confidence threshold:

```bash
python train.py --data-dir data/train --strategy unified --model cnn --epochs 10 --temperature 1.0 --unknown-threshold 0.65 --num-workers 6 --output-dir runs/unified-cnn-threshold
```

Two-stage silence handling trains a speech detector first, then a command classifier:

```bash
python train.py --data-dir data/train --strategy two-stage --model cnn --epochs 10 --num-workers 6 --output-dir runs/two-stage-cnn
```

To train the detector once and reuse it later:

```bash
python train.py --data-dir data/train --strategy detector-only --detector-model cnn --epochs 10 --num-workers 6 --output-dir runs/detector-cnn
```

Then train only the command model, using that detector as stage 1:

```bash
python train.py --data-dir data/train --strategy two-stage --detector-checkpoint runs/detector-cnn/detector_best.pt --filter-command-train-with-detector --model cnn --epochs 10 --num-workers 6 --output-dir runs/two-stage-cnn-reuse-detector
```

To calibrate command confidence and send low-confidence speech clips to `unknown`:

```bash
python train.py --data-dir data/train --strategy two-stage --detector-checkpoint runs/detector-cnn/detector_best.pt --model cnn --epochs 10 --calibrate-confidence --num-workers 6 --output-dir runs/two-stage-cnn-calibrated
```

You can also set the threshold manually:

```bash
python train.py --data-dir data/train --strategy two-stage --detector-checkpoint runs/detector-cnn/detector_best.pt --model cnn --epochs 10 --temperature 1.0 --unknown-threshold 0.65 --num-workers 6 --output-dir runs/two-stage-cnn-threshold
```

For the stronger Conformer-style model:

```bash
python train.py --data-dir data/train --model conformer --epochs 10 --spec-augment --seed 1337 --num-workers 6 --output-dir runs/conformer-seed1337
```

For the CNN-RNN hybrid:

```bash
python train.py --data-dir data/train --model cnn-rnn --epochs 10 --seed 1337 --num-workers 6 --output-dir runs/cnn-rnn-seed1337
```

Two-stage with the Conformer command classifier:

```bash
python train.py --data-dir data/train --strategy two-stage --detector-model cnn --model conformer --epochs 10 --spec-augment --num-workers 6 --output-dir runs/two-stage-conformer
```

Outputs are written to `runs/simple-kws` by default, or to the directory passed with `--output-dir`:

- `best.pt` best validation checkpoint
- `history.json` per-epoch metrics
- `metrics.json` final validation/test summary
- `classification_report.csv` precision, recall, F1, support per class
- `confusion_counts.csv` and `confusion_row_normalized.csv`

## Optional silence WAV generation

Training creates silence examples on the fly. To materialize inspectable 1 second WAV clips:

```bash
python prepare_silence.py --data-dir data/train --output-dir data/generated/silence --count 1000
```
