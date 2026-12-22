# Read Once, Answer Many

**Query-Located KV-Cache Recomputation for Collaborating LLM Agents**

Research artifact for the IEEE CSCWD 2027 submission.

A sender reads a shared context. Each receiver reuses the sender's keys and values after rotary position correction. Given a 4,096-token recomputation budget, WIN uses the question's attention to choose a window. POS always uses the most recent window. The [implementation](src/latentbridge/oneread.py) includes both policies, the locator, cache reuse and baseline routines.

## Reproduce the reported results on CPU

From the repository root, run the following command with Python 3.13. The replay uses only the standard library. It reads local records and requires no models, credentials, GPU or network access.

```sh
python3 scripts/reproduce.py
```

The script reanalyzes eight report shards, checks both complete analysis objects against the archived JSON, then recomputes the timing ratios from 20 measurements. It exits with an error on disagreement. Results go to `build/qw_analysis.json`, `build/qx_analysis.json` and `build/timing.json`. Allow a few minutes for 10,000 bootstrap resamples per comparison.

| Study and model pair | Sessions | Questions | POS accuracy | WIN accuracy | WIN − POS, percentage points (95% CI) |
|---|---:|---:|---:|---:|---:|
| [Study 1 · ShiftLog · Qwen3](results/qw-1127/qw_analysis.json) | 600 | 3,600 | 46.4% | 52.2% | +5.8 [4.5, 7.2] |
| [Study 2 · QuALITY · Qwen3](results/qx-1129/qx_analysis.json) | 300 | 1,613 | 64.6% | 66.6% | +2.0 [0.6, 3.6] |
| Study 2 · QuALITY · Qwen2.5 | 200 | 1,091 | 71.9% | 71.7% | −0.2 [−1.4, 0.9] |
| Study 2 · ShiftLog · Qwen2.5 | 200 | 1,200 | 32.9% | 35.5% | +2.6 [1.1, 4.1] |

The two QuALITY cells reuse some questions. Their 2,704 observations count evaluations across the two model pairs. WIN's gain on QuALITY was concentrated in the Qwen3 pair. See [Study 2 analysis](scripts/analyze_qx.py) for the four primary contrasts and Holm correction.

The [separate timing benchmark](results/oneread-bench-1128/bench.json) used five sessions per receiver count on one GPU. With one question per receiver, the median WIN time relative to independent reads was 1.307, 0.980, 0.775 and 0.710 for 1, 2, 4 and 6 receivers. One set of weights represented multiple receivers executed sequentially. This benchmark does not measure accuracy, network transfer or concurrent model residency.

## Follow an experiment

| Material | What to inspect |
|---|---|
| [Cache transfer](src/latentbridge/kv_handoff.py) and [window selection](src/latentbridge/oneread.py) | Model compatibility, key rotation, layer and token selection, recomputation |
| [ShiftLog generator](src/latentbridge/benchmarks/narrative_3a.py) and [session construction](scripts/run_kv_handoff_bdprime.py) | The internal task name is D1. The generators use separate train and test templates. |
| [Study 1 protocol](docs/QW_PREREG.md) · [runner](scripts/run_kv_handoff_qw.py) · [statistics](scripts/analyze_qw.py) | QW, including the oracle comparison and position breakdown |
| [Study 2 protocol](docs/QX_PREREG.md) · [runner](scripts/run_kv_handoff_qx.py) · [statistics](scripts/analyze_qx.py) | QX, including multi-article QuALITY packing, matched layer and token baselines |
| [Run instructions](docs/RUN.md) | Model IDs, seeds, profiles, hardware and commands for new inference |

The Chinese study plans include dated amendments. Copies here omit private storage and account details.

## Test the implementation

Use a fresh Python 3.13 environment. The tests use small local models and require no downloaded weights.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
HF_HUB_OFFLINE=1 python -m pytest -q
```

The report shards contain evaluation records, answer labels and timing measurements. Third-party model weights and article text are excluded. Obtain them separately under the source providers' terms if running new inference.
