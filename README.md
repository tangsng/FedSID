# FedSID — code for the manuscript "Steering local training against idiosyncratic client drift in federated learning"

Python + PyTorch implementation of the federated learning algorithms compared in the paper
(FedAvg, FedProx, SCAFFOLD, FedDyn, FedDC, GHBM, FedExP, FedSAM, MoFedSAM and the proposed \ours{}), together
with the experiment launcher, the figure/table generator and the reference checker.
All experiments were executed on an NVIDIA H100 PCIe 80 GB node (Ubuntu 22.04, PyTorch 2.10, CUDA 12.8).

## Layout

```
src/main.py            entry point: one federated run = one process on one GPU
src/client.py          batched local solvers (all sampled clients of a round are trained in parallel with torch.func.vmap)
src/server.py          server aggregation rules + consensus / idiosyncratic decomposition of the updates
src/data.py            CIFAR-10 / CIFAR-100 / SVHN / EMNIST loaders and non-IID partitions (Dirichlet with equal client sizes,
                       quantity-skewed Dirichlet, shards, IID, per-client colour jitter for feature skew)
src/models.py          ResNet-18 with GroupNorm, small CNN (FedDyn/SCAFFOLD), MLP (tests)
src/utils.py           seeding, logging, tensor helpers, GPU-side augmentation
src/client_seq.py      sequential reference implementation of the local solver (used by the equivalence test)
src/server_seq.py      sequential reference server
tests/test_equivalence.py   proves that the batched solver == sequential solver (strict fp32)
scripts/gen_runs.py    generates the run lists of every experiment phase (pilot*, main, abl, sens, part, samf)
scripts/launch.py      memory-aware parallel launcher (several runs share one GPU)
scripts/status.py      table of finished runs (accuracy over the last ten rounds)
scripts/traj.py        accuracy trajectories + update-geometry diagnostics
scripts/make_figures.py  builds every figure / table of the paper from results/*.json
scripts/model_viz.py    post-hoc visualisations from real saved models: filter-normalised loss landscapes, t-SNE of
                        test features, label-count matrices of the partitions (-> results/viz_*.npz)
scripts/fill_placeholders.py   fills the %%KEY%% placeholders of the manuscript with values computed from results/
scripts/check_paper.py  final consistency check: every number quoted in the manuscript is recomputed from results/
scripts/verify_refs.py   on-line verification of every reference (CrossRef + Semantic Scholar) -> paper/refs.bib
scripts/eswa_survey.py  turns the ScienceDirect dumps in refs/eswa_survey/ into a readable survey (summary.md)
refs/eswa_survey/       five ESWA federated-learning full texts (outline, captions, text) and the style guide
```

## Reproduce

```bash
# 1. data (downloaded automatically into ./data by torchvision)
# 2. equivalence of the batched and the sequential solver (strict fp32)
python3 tests/test_equivalence.py mlp
# 3. one run
python3 src/main.py --method ours --dataset cifar10 --partition dir --alpha_dir 0.1 \
                    --alpha 0.03 --lr 0.05 --rho 0.05 --lam 0.5 --rounds 200 --seed 42
# 4. the main comparison (8 baselines + ours, 4 settings, 5 seeds, 200 rounds), 5 concurrent runs per GPU
python3 scripts/gen_runs.py main --model cnn --rounds 200 > runlists/main_cnn.jsonl
python3 scripts/launch.py runlists/main_cnn.jsonl --per_gpu 5
# 5. figures + tables
python3 scripts/make_figures.py --model cnn --rounds 200
```

## Protocol

* 100 clients with equal numbers of samples (500 for CIFAR); class proportions ~ Dirichlet(alpha).
* 10 % of the clients are sampled per round (5 % / 50 % in the participation experiment).
* 5 local epochs, batch size 50, local SGD without momentum, weight decay 5e-4, constant step size.
* Method-specific hyper-parameters are listed in `METHOD_DEFAULTS` of `scripts/gen_runs.py`.
* 200 communication rounds, seeds 42 / 43 / 123 / 456 / 789. Reported accuracy = mean over the last ten rounds of a
  run, mean +- std over seeds (ddof = 0).
* `results/<run_id>.json` stores the configuration, the per-round test accuracy / loss and the
  update-geometry diagnostics (coherence, idiosyncratic ratio, cosine between the local gradient and the
  fed-back direction, persistence of the direction) of every run; `logs/<run_id>.log` is the console log.
