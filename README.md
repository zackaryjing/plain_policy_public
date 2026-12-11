# Plain Policy for LIBERO

Plain Policy is a visual imitation-learning policy for tabletop manipulation. It combines two camera streams, robot proprioception and a task ID to predict a chunk of robot actions.

## LIBERO results

We trained a separate policy for each task suite using 1,466 OpenVLA demonstrations for training and 227 for offline validation. Each suite was evaluated over 10 tasks with 50 initial states per task.

| Suite | Training demos | Validation demos | Successful rollouts | Success rate |
| --- | ---: | ---: | ---: | ---: |
| Object | 400 | 54 | 492 / 500 | 98.4% |
| Spatial | 378 | 54 | 488 / 500 | 97.6% |
| Goal | 363 | 65 | 470 / 500 | 94.0% |
| Long | 325 | 54 | 397 / 500 | 79.4% |
| **Overall** | **1,466** | **227** | **1,847 / 2,000** | **92.35%** |

The [per-task results](results/libero.csv) come from the recorded benchmark run. For checkpoint selection, we screened initial states 0–4 per task. The full results include all 50 states. Evaluation on states 5–49 gave 1,658 successes in 1,800 rollouts (92.11%).

## Policy

- Independent ImageNet-initialized ResNet-50 backbones encode the fixed and wrist cameras. Each backbone retains dense spatial features from the last four frames at 224 × 224 resolution.
- The decoder attends to the visual features with camera and spatiotemporal embeddings, the robot's end-effector and gripper state, and a learned task-ID embedding.
- A 12-layer ACT-style Transformer decoder predicts 16 seven-dimensional actions in one pass. At rollout time, the policy executes five actions before replanning. The decoder is deterministic and trained with a Smooth L1 action loss.

## Setup

The benchmark recipe uses Linux, Python 3.10 and CUDA. Set up the project and simulator from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[test]' -r requirements-libero.txt

git init .libero-source
git -C .libero-source fetch --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git 8f1084e3132a39270c3a13ebe37270a43ece2a01
git -C .libero-source checkout --detach FETCH_HEAD
python scripts/configure_libero.py .libero-source
export PYTHONPATH="$PWD/.libero-source${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$PWD/.libero-config"
export MUJOCO_GL=egl
```

For CPU checks, install the CPU builds of PyTorch and torchvision and run `python -m pytest -q` after installing the project with its `test` extra. The tests exercise the model, data conventions and training checkpoint resume with generated fixtures.

## Prepare demonstrations

Download and convert the [OpenVLA LIBERO demonstrations](https://huggingface.co/datasets/openvla/modified_libero_rlds) in a separate CPU environment. The manifests in [data_sources](data_sources) pin the upstream revision and file checksums. An Object-suite download is several gigabytes.

```bash
python3.10 -m venv .venv-data
.venv-data/bin/python -m pip install -r requirements-data.txt

suite=libero_object
manifest=data_sources/openvla_object.json
rlds_dir="data/rlds/$suite"
hdf5_dir="data/hdf5/$suite"

PYTHONPATH="$PWD/src" .venv-data/bin/python -m plain_policy.fetch_openvla \
  --manifest "$manifest" --destination "$rlds_dir" --workers 8
PYTHONPATH="$PWD/src" .venv-data/bin/python -m plain_policy.convert_openvla \
  --source "$rlds_dir/${suite}_no_noops/1.0.0" --output "$hdf5_dir" --resolution 224
```

For the other suites, use `libero_spatial`, `libero_goal` or `libero_10` with the corresponding Spatial, Goal or Long manifest.

## Train and evaluate

Run the following in the training environment for each suite. The rollout screen runs every five epochs and selects `best_rollout.pt`. Training and evaluation outputs go under `runs/`.

```bash
suite=libero_object
run_dir="runs/$suite"

python -m plain_policy.train \
  --suite "$suite" --data-dir "data/hdf5/$suite" --output "$run_dir" \
  --epochs 40 --batch-size 32 --effective-batch 256 --workers 8 --seed 2 \
  --image-size 224 --render-size 256 --observation-frames 4 --separate-camera-encoders \
  --min-validation-demos 5 --rollout-every 5 --rollout-workers 8 \
  --rollout-render-mode visual-only

python -m plain_policy.evaluate \
  --suite "$suite" --checkpoint "$run_dir/best_rollout.pt" \
  --output "$run_dir/eval-full" --init-start 0 --trials 50 --workers 8 \
  --render-mode visual-only
```

For distributed training, launch the same training command with `torchrun --standalone --nproc_per_node=2 -m plain_policy.train`. Batch size is per process and effective batch size is global. To resume at an epoch boundary, pass `--resume "$run_dir/last.pt"` with the same training settings.

The evaluator saves rollout outcomes in `results.json`, along with videos and action traces. Running the same command again resumes the evaluation from the episodes already saved. The source release includes the benchmark recipe and result counts. Evaluation uses a checkpoint produced by training.

## References

- [ACT](https://github.com/tonyzhaozh/act) for action chunking and the Transformer policy design
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) for manipulation tasks and simulation
- [OpenVLA LIBERO evaluation](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/run_libero_eval.py) for the rollout protocol and [OpenVLA data](https://huggingface.co/datasets/openvla/modified_libero_rlds) for demonstrations
