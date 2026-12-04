# VRef-STG

Code and manifests for reference-image spatiotemporal grounding. The repository
supports single-case inference, VRef Bench evaluation, and Qwen3/Qwen3.5 SFT and
RLVR training. Model weights and media are distributed separately.

## Models and datasets

All checkpoints and datasets are available on ModelScope:

| Resource | Description | Download |
| --- | --- | --- |
| VRef-STG Qwen3-VL-8B | Fine-tuned checkpoint, step 122 | [ModelScope](https://www.modelscope.cn/models/naptmn/VRef-STG-Qwen3-VL-8B) |
| VRef-STG Qwen3.5-9B | Fine-tuned checkpoint, step 145 | [ModelScope](https://www.modelscope.cn/models/naptmn/VRef-STG-Qwen3.5-9B) |
| VRef-STG-55K | 54,844 training examples and two 12K RLVR selections | [ModelScope](https://www.modelscope.cn/datasets/naptmn/VRef-STG-55K) |
| VRef-STG-Bench | 325 positive and 325 negative evaluation examples | [ModelScope](https://www.modelscope.cn/datasets/naptmn/VRef-STG-Bench) |

Each ModelScope repository includes download instructions. The dataset cards
also document the annotation format and media layout.

## Data layout

Arrange the code, datasets, and downloaded model weights as follows:

```text
workspace/
├── VRef-STG/
├── VRef-STG-55K/
├── VRef-Bench/
└── weights/
    ├── qwen3/
    └── qwen35/
```

`VRef-STG-55K` contains 54,844 training samples, including 9,141 negative
samples, the 12K RLVR selections for both model families, and their referenced
media. `VRef-Bench` contains 325 positive and 325 negative samples. The two
splits use the names `positive` and `negative` throughout the CLI, manifests,
annotations, prediction files, and reports.

Use Python 3.10 or newer to download the resources:

```bash
python -m pip install 'modelscope-hub>=0.7.2,<0.8'
```

Run the following from this repository's root to create the layout above.
Download the model family you want to use:

```python
from modelscope_hub import HubApi

api = HubApi(endpoint="https://modelscope.cn")
api.download_repo("naptmn/VRef-STG-55K", "dataset", local_dir="../VRef-STG-55K")
api.download_repo("naptmn/VRef-STG-Bench", "dataset", local_dir="../VRef-Bench")

# Qwen3-VL-8B
api.download_repo("naptmn/VRef-STG-Qwen3-VL-8B", "model", local_dir="../weights/qwen3")

# Qwen3.5-9B
api.download_repo("naptmn/VRef-STG-Qwen3.5-9B", "model", local_dir="../weights/qwen35")
```

## Environment and weights

Create separate environments from `requirements-qwen3.txt` and
`requirements-qwen35.txt`. Use the Qwen3-VL-8B checkpoint with the Qwen3 environment
and the Qwen3.5-9B checkpoint with the Qwen3.5 environment. The commands below
use the downloaded models under `../weights/`.

## Inference

Single-case inference and benchmark evaluation use 2 FPS, 4–448 video frames,
BF16, eager attention, greedy decoding, and a 128-token output limit by default.

```bash
python -m vref_stg.infer \
  --model ../weights/qwen3 \
  --video ../examples/video.mp4 \
  --reference-image ../examples/reference.png \
  --query 'Find the target in the video and return timestamps and endpoint boxes.'
```

The two-GPU benchmark runner writes resumable prediction shards and summary
reports to the ignored `runs/evaluations/` directory:

```bash
MODEL_PATH=../weights/qwen3 MODEL_SLUG=qwen3_8b bash scripts/evaluate.sh
```

The report contains Temporal IoU, Spatial Start/End/Avg, JGS (T-w bbox),
VRef Score, Neg Acc, inference errors, and format failures.

## Training

The full recipes use eight GPUs for Qwen3 SFT and 16 GPUs for Qwen3.5 SFT and
RLVR. They read the sibling `VRef-STG-55K` directory and log locally by default.

```bash
MODEL_PATH=../weights/qwen3-base bash scripts/train.sh qwen3 sft
MODEL_PATH=../weights/qwen35-base bash scripts/train.sh qwen35 sft
MODEL_PATH=../weights/qwen3-sft bash scripts/train.sh qwen3 rlvr
MODEL_PATH=../weights/qwen35-sft bash scripts/train.sh qwen35 rlvr
```

For an eight-sample, one-step connectivity check on two GPUs:

```bash
MODEL_PATH=../weights/qwen3-base CUDA_VISIBLE_DEVICES=0,1 \
  bash scripts/smoke_train.sh qwen3 sft
```

Replace `qwen3 sft` with `qwen35 sft`, `qwen3 rlvr`, or `qwen35 rlvr` to check
the other training paths. The RLVR paths use the fixed 12K selections under
`VRef-STG-55K/selected/`. The joint reward for positive samples is
`0.7 * temporal_iou + 0.3 * temporal_iou * mean(endpoint_bbox_iou)`; negative
samples require the exact no-target answer. Diagnostic temporal, bbox, and
format rewards carry zero training weight.

## Licenses

The code includes upstream-derived components with their original license and
NOTICE files under `LICENSES/`. Check the licenses for model weights and media
before redistribution.
