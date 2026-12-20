# Ctrl-World BTP · Memory retrieval for robot world models

This B.Tech thesis project studies which past observations help an action-conditioned robot world model predict future frames. It builds on [Control-World](https://github.com/Robert-gyj/Ctrl-World) by Yanjiang Guo, Lucy Xiaoyang Shi, Jianyu Chen and Chelsea Finn ([paper](https://arxiv.org/abs/2510.10125)). The BTP adds dynamic memory selectors V1/V2, offline evaluation and V3 teacher-supervised retrieval experiments. V3 scorer accuracy is not a demonstrated rollout improvement.

[Architecture](docs/ARCHITECTURE.md) · [Provenance](docs/UPSTREAM_AND_CONTRIBUTIONS.md) · [Development](docs/DEVELOPMENT.md) · [Migration](docs/MIGRATION.md) · [Experiment records](docs/experiments/README.md) · [Verified scorer workflow](docs/EXPERIMENTS.md)

## Layout

| Work | Location |
| --- | --- |
| World model, adapter and memory selectors | [models](models/) |
| DROID preparation and loading | [preprocessing](preprocessing/), [dataset](dataset/) |
| Training and rollout | [training](training/), [inference](inference/) |
| Retrieval datasets and frozen teacher | [retrieval](retrieval/) |
| Metrics, VLM and scorer comparison | [eval](eval/README.md) |
| Settings and run specifications | [configs](configs/) |
| Laptop tools and compound launches | [scripts](scripts/) |
| Regression tests | [tests](tests/), [evaluation tests](eval/tests/) |

## Setup

Run from the checkout root. For a **new private environment** on Linux:

```bash
conda create -n ctrl-world python=3.11
conda activate ctrl-world
python -m pip install -r requirements.txt
```

The [requirements](requirements.txt) target CUDA 12.8 PyTorch wheels. Check driver compatibility and FFmpeg availability. Policy interaction separately requires [OpenPI](https://github.com/Physical-Intelligence/openpi) and its DROID policy weights; see the [evaluation guide](eval/README.md) for optional VLM dependencies. Never update a shared environment in place.

Place [SVD](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid) in `checkpoints/svd`, [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) in `checkpoints/clip` and the [world model](https://huggingface.co/yjguo/Ctrl-World) at `checkpoints/ctrl-world/checkpoint-10000.pt`. Use trusted weights only. The action adapter ships with the repository.

Start with the [example data](dataset_example/) and [split metadata](dataset_meta_info/). For [full DROID](https://huggingface.co/datasets/cadene/droid_1.0.1), inspect `python -m preprocessing.extract_latent --help` and `python -m preprocessing.create_meta_info --help`. Use fresh destinations, matching split manifests, per-dataset statistics and the same preprocessing version as the experiment. Metadata creation writes by dataset name; never regenerate over existing evidence. Check inherited paths in [world settings](configs/world_model.py) and [policy settings](configs/policy_eval.py) before launch.

## Run examples

These are independent command templates, not permission to run jobs. These world-model commands are manual; the [managed ledger](docs/EXPERIMENTS.md) covers the two scorer trainers and CPU probe. Set RUN to a fresh run directory for each job and NPZ_DIR to the appropriate evaluation_data directory. Override resource paths explicitly.

```bash
resources=(--dataset_root_path dataset_example --dataset_meta_info_path dataset_meta_info
  --dataset_names droid_subset --svd_model_path checkpoints/svd --clip_model_path checkpoints/clip
  --ckpt_path checkpoints/ctrl-world/checkpoint-10000.pt)

WANDB_MODE=offline accelerate launch --module training.train_wm "${resources[@]}" --output_dir "${RUN:?}/checkpoints"

python -m inference.replay_dynamic_memory "${resources[@]}" --dynamic_memory_v2 --output_dir "${RUN:?}/rollouts"

python -m eval.scripts.run_evaluation --input_dir "${NPZ_DIR:?}" --output_dir "${RUN:?}/metrics" --device cpu
```

Use --dynamic_memory instead for V1. The separate baseline is `python -m inference.replay_baseline`; check its fixed output conventions before use. For keyboard and policy modules, see [canonical commands](docs/MIGRATION.md). For V3, start with `python -m retrieval.build_retrieval_manifest --help` and the [pairwise run example](docs/EXPERIMENTS.md).

## Laptop → WSL

Edit and test locally, inspect the source inventory, review a checksum preview and obtain exact approval before transfer. Run separately approved jobs through the guarded runner; inspect exit status and retrieve only requested evidence. See [remote workflow](docs/remote.md). Keep Git, authentication and Codex on the laptop.

## Attribution

Control-World derives from [Stable Video Diffusion](https://github.com/Stability-AI/generative-models) and uses OpenPI for policy interaction. See the [license](LICENSE.txt). Original citations:

```
@article{guo2025ctrl,
  title={Ctrl-world: A controllable generative world model for robot manipulation},
  author={Guo, Yanjiang and Shi, Lucy Xiaoyang and Chen, Jianyu and Finn, Chelsea},
  journal={arXiv preprint arXiv:2510.10125},
  year={2025}
}
@article{guo2026vlaw,
  title={Vlaw: Iterative co-improvement of vision-language-action policy and world model},
  author={Guo, Yanjiang and Lee, Tony and Shi, Lucy Xiaoyang and Chen, Jianyu and Liang, Percy and Finn, Chelsea},
  journal={arXiv preprint arXiv:2602.12063},
  year={2026}
}
```
