# MAE on small, domain-shifted datasets

CS 444 project: a from-scratch reimplementation of Masked Autoencoders (He et al., CVPR 2022), checked against the official code on CIFAR-10, then a leave-one-out ablation of MAE's design choices under continued pretraining on EuroSAT (satellite) and PathMNIST (histology).

## Phases

| Phase | What | Where |
|---|---|---|
| 0 | Shared setup: tests, saved splits, weight checksums, smoke test, speed | `notebooks/phase0_setup.ipynb` |
| 1 | CIFAR-10 reimplementation check (C-randinit, C-r75, C-official, C-r40/60/90, C-raw) | `notebooks/mae_phase1_cifar10.ipynb` (self-contained) |
| 2-4 | Domain baselines, default D, leave-one-out runs, seeds, data sweep, fine-tuning | `scripts/run.py` with run IDs from `configs/runs.yaml` |

## Layout

```
maeproj/            package
  model.py          MAE (official module names), block masking via noise, norm_pix/raw/hog targets, freezing, drop path
  masking.py        random and BEiT-style block masking (exact masked count)
  targets.py        HOG target in torch (9 bins, 8x8 cells, per patch, L2-normalised)
  pretrained.py     ImageNet MAE / supervised DeiT-B loading into our model, checksums
  data.py           CIFAR-10, EuroSAT (saved split), PathMNIST 128 px, fake data; transforms
  train.py          fixed-step pretraining, grad accumulation, warmup + cosine, AMP, resume
  evaluate.py       cached features, kNN (k=20, T=0.07), linear probes (1.0/0.1/0.01 labels, 3 seeds), AUC
  finetune.py       end-to-end fine-tuning (layer decay 0.65, drop path 0.1, mixup/cutmix, RandAugment)
  results.py        per-run JSON + shared CSV schema
  official.py       clones/patches the official MAE code for the equivalence test (not vendored, CC BY-NC 4.0)
configs/            base.yaml (default D), eurosat/pathmnist/cifar.yaml, eval.yaml, runs.yaml
scripts/            make_splits, check_weights, smoke_test, run, collect_results, make_corruptions
tests/              pytest suite (runs on CPU in ~5 s; equivalence test needs GitHub access)
splits/             saved splits, committed after Phase 0
results/            small JSON reports committed by both teammates
```

## Quickstart

```bash
pip install -r requirements.txt          # torch from the environment
pytest -q                                # all tests must pass
python scripts/smoke_test.py             # per-variant losses + speed
python scripts/run.py E-D                # pretrain + evaluate one run (resumes automatically)
python scripts/run.py E-D --max-steps 5000           # stop early; run again later to continue
python scripts/run.py E-D --set train.micro_batch=64 # fits smaller GPUs; same effective batch
python scripts/collect_results.py outputs/results teammate_results/   # CSV + leave-one-out deltas
```

## Run IDs

`<domain>-<name>[-s2]`: domain `C` (CIFAR-10), `E` (EuroSAT), `P` (PathMNIST). `X-<name>` in `configs/runs.yaml` applies to both E and P. `-s2` reruns with seed 1.

| Run | Change from default D |
|---|---|
| X-noadapt | no continued pretraining (ImageNet MAE as is) |
| X-sup | supervised ImageNet ViT-B (DeiT-B), no pretraining |
| X-D | default D: ImageNet MAE init, 128 px, patch 16, ratio 0.75 random, norm-pix target, decoder 4 x 512, all layers, 20k steps at batch 256 |
| X-r40, X-r90 | mask ratio 0.40 / 0.90 |
| X-block | block-wise masking (BEiT style) |
| X-raw, X-hog | raw pixel / HOG target |
| X-dec1 | 1-block decoder |
| X-freeze | first 6 encoder blocks frozen |
| E-D-10/25/50 | 10 / 25 / 50% of the unlabeled EuroSAT train set |
| X-best, P-eurotuned | filled in after the leave-one-out results (P-eurotuned = Path 2) |

## Phase 0 checklist

Both teammates, on Kaggle with GPU and Internet on:

- [ ] Same commit of this repo (`git log -1` printed at the top of the Phase 0 notebook).
- [ ] `pytest` passes, including `test_official.py` (not skipped).
- [ ] Person A: `splits/eurosat_split.json` and `splits/pathmnist_subsets.json` committed; md5 recorded here: EuroSAT `________`, PathMNIST `________`.
- [ ] `results/weights_<machine>.json`: `mae_in_file_md5` and both `*_source_fingerprint` values identical for A and B.
- [ ] `results/smoke_<machine>.json`: losses for every variant match to about 3 decimals.
- [ ] Speed recorded: seconds per step and peak memory at `micro_batch` 128; if out of memory, lower `micro_batch` (effective batch stays 256).
- [ ] Baselines X-noadapt and X-sup run on each domain (sanity check of data + weights).

## Must be identical on both machines

Code commit; `requirements.txt`; weight checksums; `configs/` (the config hash is printed and saved per run); effective batch 256; saved splits; preprocessing (128 px bicubic, ImageNet normalisation); corruption sets (`scripts/make_corruptions.py`, per-image seeds); evaluation protocol (`configs/eval.yaml`); seeds; results schema (`maeproj/results.py`). Each effect size Delta = metric(D) - metric(ablated) is computed from runs on the same machine.

## Notes

- Fixed sin-cos positional embeddings are regenerated for the 8x8 grid; DeiT's learned ones are bicubically interpolated and then kept fixed.
- Block masking and all other strategies use the same `random_masking` with a custom noise tensor, so the masked count is identical across strategies.
- RandAugment uses `mmax9`: at magnitude 10 the posterize op asks for 0 bits, which current Pillow rejects.
- On Kaggle each version starts with an empty `/kaggle/working`; attach the previous version's output and copy `ckpt/` back to resume long runs.
