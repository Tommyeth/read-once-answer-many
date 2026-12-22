# Running new inference

The repository's default [CPU replay](../README.md) checks archived measurements. The commands below run new model inference and require substantial GPU memory and time. Run them from the repository root after installing the implementation dependencies. Use a CUDA-enabled PyTorch build with BF16 support and enough space for the two models and long-context caches. A 40 GB A100 ran the Qwen3 QuALITY cells. Some Qwen2.5 runs used an RTX PRO 6000. A 40 GB device ran out of memory with the earlier full-logit prefill. The recorded amendment in [QX](QX_PREREG.md) explains the last-position optimization.

| Internal ID | Sender | Receiver |
|---|---|---|
| i2q3 | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) |
| q25s7 | [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B) | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |

QuALITY uses the train split from [emozilla/quality](https://huggingface.co/datasets/emozilla/quality). The runner downloads the named Parquet file and packs articles in seeded order. ShiftLog is generated locally. The runners use model names from the original experiments. If upstream files change, archive the exact revisions used for a new run. GPU type, kernels and model revisions can change results or timing.

## Study 1

Run the four 150-session shards with the archived training-template locator. Use a new output directory for a fresh experiment.

```bash
set -e
p3=results/qw-1127/out_qw_profile/qw_profile.json
for start in 0 150 300 450; do
  python scripts/run_kv_handoff_qw.py --stage eval --profile-json "$p3" \
    --sessions 150 --session-start "$start" --out runs/qw --tag "_$start"
done
python scripts/analyze_qw.py runs/qw/qw_report_*.json --out runs/study1.json
```

To refit the locator, run `python scripts/run_kv_handoff_qw.py --stage profile --out runs/profile3` and use the resulting `qw_profile.json`. Keep the profile separate from the test data.

## Study 2

```bash
set -e
p3=results/qw-1127/out_qw_profile/qw_profile.json
p25=results/qx-1129/out_qx_q25_prof/qx_profile_q25.json
for start in 0 150; do
  python scripts/run_kv_handoff_qx.py --pair i2q3 --task quality --seed 20811201 \
    --sessions 150 --session-start "$start" --profile-json "$p3" --out runs/qx --tag "_i2q3_q_$start"
done
python scripts/run_kv_handoff_qx.py --pair q25s7 --task quality --seed 20811201 \
  --sessions 200 --profile-json "$p25" --out runs/qx --tag _q25_q
python scripts/run_kv_handoff_qx.py --pair q25s7 --task d1 --seed 20821201 \
  --sessions 200 --profile-json "$p25" --out runs/qx --tag _q25_d
python scripts/analyze_qx.py runs/qx/qx_report_*.json --out runs/study2.json
```

To refit the second locator, run `python scripts/run_kv_handoff_qx.py --stage profile --pair q25s7 --task d1 --out runs/profile25`. The LAYER baseline also needs the two included `ada_profile.json` files at the paths in `LAYER_PROFILES`. QX uses the latest amended runner for all cells. Archived reports retain measurements taken before and after the change.

## Timing only

```sh
python scripts/oneread_bench.py --sessions 5 --receivers 1,2,4,6 --questions 1 \
  --seed 20791201 --profile-json results/qw-1127/out_qw_profile/qw_profile.json \
  --out runs/timing.json
```

Use the median of within-session ratios, as in the benchmark script. Session results are independent of the accuracy tables.
