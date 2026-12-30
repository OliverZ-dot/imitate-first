# Experiment guide

## Audit saved results

The included [trial archive](study/data/trials.npz) contains 23,800 rows across 56 policy and cohort combinations. Each row stores the evaluation seed, demonstration row, hit, executed commands, predicted transitions and routing decision. Read with `numpy.load(..., allow_pickle=False)`. The task identifier is the array key. Several arrays share starts, so the row count is not a count of independent tasks.

```bash
python -m pip install numpy pillow matplotlib
python study/scripts/analyze.py
python study/scripts/check.py
python study/scripts/draw.py
python scripts/export_site.py
```

These commands recompute the path statistics, audit the paper, draw plots and export the interactive data. The source data for the website are `scenes.npz`, `scenes.csv`, `domains.npz` and `trials.npz`. The reference implementation illustrates the constraint with a toy cost. The simulator uses the full batched controller in `horizon/policy.py`. The optional extraction scripts read outputs from trained models and previously completed rollouts.

## Fresh PushT training

Training uses Linux, Bash, a compatible PyTorch build and four visible accelerators. A model-free numerical audit is usually sufficient for checking the reported numbers. Original library versions are recorded in [horizon/runtime.json](horizon/runtime.json). Install PyTorch and torchvision for your hardware first. The simulator requires a checkout because the code reads its YAML configuration directly.

```bash
git clone https://github.com/galilai-group/stable-worldmodel.git benchmark/vendor/swm
git -C benchmark/vendor/swm checkout 9a66d7d020043c8efb507f45373e808714f0842d
python -m pip install -e benchmark/vendor/swm
python -m pip install numpy==2.2.6 scikit-learn==1.7.2 gymnasium==1.2.2 pymunk==7.2.0 pygame==2.6.1 h5py==3.14.0 hdf5plugin transformers einops opencv-python-headless hydra-core shapely
```

Supply the upstream files in this checkout and verify their digests with `python -m scripts.pusht check`. The archive digest in [INPUTS.sha256](INPUTS.sha256) is for the uncompressed HDF5.

| Source | Local path |
| --- | --- |
| [LeWM PushT checkpoint](https://huggingface.co/quentinll/lewm-pusht) | `stable_worldmodel/hf_pusht/weights.pt` and `config.json` |
| [LeWM PushT expert dataset](https://huggingface.co/datasets/quentinll/lewm-pusht) | Decompress `pusht_expert_train.h5.zst` to `confirm/cache/pusht/official.h5` |

Start in a fresh checkout. Commands below create substantial training data. Choose the four devices before sourcing the environment. Local slot 0 means the first visible GPU.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
source horizon/env.sh
python -m scripts.pusht check
python -m scripts.pusht prepare
python -m scripts.pusht evaluate --round 0
python -m scripts.pusht train
python -m scripts.pusht evaluate --round 9
```

Preparation builds the official sample indices, visual readouts, embedding bank, slow-feature metric and offline prior. Training collects 210 batches in nine rounds. Rounds 1 to 3 keep the offline prior. Rounds 4 to 9 also distill a new prior. Completed stages write marker files. Keep a separate checkout for each independent training run.

Evaluation runs the six matched schedule and budget combinations on ten batches of 50 starts per checkpoint. It writes native trial arrays to `horizon/results/eval/<condition>/off/<seed>.npz`. `hit` indicates success. `search_calls × iterations × 300 × 5 / 50` gives the mean number of predicted transitions per start for a batch. The short task, extra holdout, adaptive selector, transfer and logged robot experiments have separate inputs. The six-condition launcher covers the primary comparison only. Their saved summaries and the study ledger can be inspected without retraining.

## Interpreting differences

At a nominal gap of 50, the first 25 commands come from the prior. Every subsequent search projects the first 24 commands to match the visual displacement and sets the last to zero. CEM refits on 30 of 300 candidates. Every generation is projected again. For a gap of 25, search begins immediately.

The simulator can consume random draws in a different order after an early hit. Device kernels and simulator versions can also change a rollout. The fixed-trial checks validate the included records. Fresh training can vary. New starts excluded from prior fitting and online collection may still overlap with world model pretraining.

