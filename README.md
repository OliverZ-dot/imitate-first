# Imitate First, Search Later for Visual Goal Reaching

[Interactive project page](https://oliverz-dot.github.io/imitate-first/) · [Paper](docs/paper.pdf) · [Experiment guide](REPRODUCE.md)

When should a visual planner leave an imitation policy alone? On PushT, searching on the first move improves early hits but can make the remaining task harder. We let imitation guide the approach. When the goal falls within one plan, we correct each candidate's endpoint before scoring it with the world model.

### Matched PushT comparison

Each controller uses the same round-nine predictor and prior, the same 500 starts and three CEM iterations per solve. The goal is 50 commands ahead.

| Controller | Success | Mean predicted transitions |
| --- | ---: | ---: |
| Continuous search | 72.8% | 12,294 |
| Deferred search | 83.8% | 7,146 |
| Deferred search with projection | **89.6%** | **5,760** |

The combined controller recovers 111 misses and loses 27 successes. Work counts predicted five-command transitions. The comparison measures neither latency nor energy. At 30 iterations, deferral alone reaches 90.4% and adding projection gives 90.0%.

### Reproduce the headline numbers

Run from the project root with Python 3.10 or newer. No GPU, network connection or checkpoints are needed once NumPy is installed.

```bash
python -m pip install numpy
python reference.py
python -m unittest discover -s tests -v
python study/scripts/check.py
```

Open [docs/index.html](docs/index.html) locally in a browser for the same interactive figures. The site reads recorded simulator states and precomputed statistics. The case gallery shows selected recoveries. The results panel includes every paired start.

### Source map

| File | What to look for |
| --- | --- |
| [reference.py](reference.py) | Single-solve NumPy implementation with an example cost |
| [horizon/policy.py](horizon/policy.py) | Batched planner, schedule, projection and ablations |
| [benchmark/fit.py](benchmark/fit.py) | Cross-fitted visual displacement readouts |
| [horizon/rounds.py](horizon/rounds.py) | Nine rounds of collection, training and distillation |
| [horizon/routing.py](horizon/routing.py) | Learned controller choice on mixed goals |
| [benchmark/shift.py](benchmark/shift.py) | Candidate updates on the short task and transfer tasks |
| [ti_jepa](ti_jepa) | Earlier representation models and diagnostics |
| [study/data](study/data) | Compact trial records, poses, training counts and paired tables |

The paper reports one online training chain. Robot results concern recorded actions and simulated tracking. The release contains no physical robot controller. See [the guide](REPRODUCE.md) for required external inputs and which results can be checked offline.

### License and credit

Original software is released under [MIT](LICENSE). The code incorporates [Planning from Imitation](https://github.com/rzh-98/planning-from-imitation) and [LeWM](https://github.com/lucas-maes/le-wm). Their original licenses and attribution remain in the vendor directories. See [third-party notices](NOTICE.md). The manuscript, fonts, upstream models and external datasets retain their own terms.

