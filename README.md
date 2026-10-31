# VRef-STG

Code and manifests for reference-image spatiotemporal grounding. The repository
supports single-case inference, VRef Bench evaluation, and Qwen3/Qwen3.5 SFT and
RLVR training. Model weights and media are distributed separately.

## Data layout

Place the three directories next to one another:

```text
workspace/
├── VRef-STG/
├── VRef-STG-55K/
└── VRef-Bench/
```

`VRef-STG-55K` contains 54,844 training samples, including 9,141 negative
samples, the 12K RLVR selections for both model families, and their referenced
media. `VRef-Bench` contains 325 positive and 325 negative samples. The two
splits use the names `positive` and `negative` throughout the CLI, manifests,
annotations, prediction files, and reports.

Verify the annotations, media paths, sizes, selections, and SHA256 manifests
before running a model:

```bash
python -m vref_stg.verify_data
```

Add `--full-media` to compute SHA256 for every media file. The manifest files
in `manifests/` mirror those distributed with the data directories.

## Environment and weights

Create separate environments from `requirements-qwen3.txt` and
`requirements-qwen35.txt`. Model weights are not included; use a compatible
checkpoint and check its composite SHA256 against `checkpoints.json` when
reproducing the reported models. The weight hosting location is left for the
distributor to fill in.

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
