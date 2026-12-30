# Energy and Carbon Efficient Object Detection

Experimental implementations and numerical results for evaluating object detection accuracy, inference throughput, GPU energy consumption, and operational carbon emission estimates across model variants, input resolutions, numerical precision levels, and deployment workloads.

## Publication

**Energy- and Carbon-Aware Benchmarking of YOLO11 for Sustainable Object Detection**

**Authors:** Athanasios Kanavos and Theofanis Aravanis

**Affiliation:** Cybersecurity, Hardware, AI and Networks Lab (CHAIN Lab), Department of Digital Systems, University of the Peloponnese, Sparta, Greece.

**Journal:** *Green* (MDPI; submitted manuscript).

## Repository Structure

| Directory | Description |
| --- | --- |
| `code/` | Python implementations of the baseline and supplementary experiments |
| `data/` | Dataset preparation protocol and split-manifest checksums |
| `results/` | Detection, GPU profiling, energy, and carbon scenario results |

## Experimental Design

The experiments use the PASCAL VOC 2007 dataset and the NVIDIA Tesla T4 GPU.

| Parameter | Baseline | Supplementary |
| --- | --- | --- |
| Models | YOLO11n, YOLO11s | YOLO11n, YOLO11s |
| Input resolutions | 256, 320, 416, 512, 640, 768, 960, 1024, 1280 | YOLO11n: 256 and 768; YOLO11s: 768 |
| Training epochs | 3 | 10 |
| Training seeds | 42 | 42, 52 |
| Training runs | 18 | 6 |
| Data partition | 7,970 training / 1,993 validation | 4,008 training / 1,003 validation / 4,952 test |
| Inference precision | FP32 | FP32 and FP16 |
| Workload | Maximum throughput | Maximum throughput and paced 10 FPS |
| GPU profiling repetitions | 5 per configuration | 3 per precision/workload condition |
| Profiling runs | 90 | 36 |

The baseline provides an exploratory comparison over the nine input resolutions. The supplementary experiments examine a prespecified subset of configurations to assess training duration, variability across two seeds, independent test evaluation, inference precision, and fixed-rate GPU energy consumption. The supplementary test partition is excluded from supplementary training and checkpoint selection. It is not an independent unseen corpus relative to every earlier baseline experiment.

The measurements quantify GPU board energy, not whole-system energy. Carbon emissions are projections based on energy consumption and specified electricity carbon intensities, not direct measurements of carbon emissions.

## Dataset

Obtain the original PASCAL VOC 2007 trainval and test archives from the [PASCAL Visual Object Classes Challenge](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/). The dataset images and annotations are not redistributed here. The preparation scripts produce the reproducible split manifests and convert the annotations to YOLO format. See [data/README.md](data/README.md) for the split protocol and checksums corresponding to the reported experiments.

## Installation

Use Python 3.11 or later, a CUDA-enabled PyTorch installation compatible with the NVIDIA Tesla T4, and NVIDIA drivers with NVML support. Install the Python dependencies:

```bash
pip install -r requirements.txt
```

The implementation uses Ultralytics 8.3.253. Pretrained weights are acquired by Ultralytics when required.

## Running the Experiments

Run the following examples from the repository root. Set the paths of the downloaded archives to their actual locations. If multiple GPUs are present, expose a single T4 for the entire execution; the profiling implementation uses the visible GPU UUID to identify its physical board. Keep other GPU workloads inactive.

```bash
ROOT="$(pwd)"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '$1 ~ /T4/ {print $2; exit}')"
test -n "$CUDA_VISIBLE_DEVICES" || { echo "Tesla T4 required"; exit 1; }
TRAINVAL="/absolute/path/VOCtrainval_06-Nov-2007.tar"
TEST="/absolute/path/VOCtest_06-Nov-2007.tar"

mkdir -p "$ROOT/local"
```

### Baseline

```bash
python code/baseline/prepare_dataset.py \
  --source "$ROOT/local/voc_raw" \
  --dest "$ROOT/local/baseline_data" --seed 42 \
  --trainval-tar "$TRAINVAL" --test-tar "$TEST"

python code/baseline/train_evaluate.py \
  --dataset "$ROOT/local/baseline_data" --output "$ROOT/local/baseline_runs" \
  --stage T4 --seed 42 --epochs 3 --batch -1

python code/baseline/benchmark_inference.py \
  --dataset "$ROOT/local/baseline_data" --output "$ROOT/local/baseline_runs" \
  --stage T4 --seed 42 --epochs 3 --repeats 5

python code/baseline/analyse.py \
  --output "$ROOT/local/baseline_runs" --dest "$ROOT/local/baseline_analysis" \
  --seed 42 --epochs 3
```

The training and benchmark scripts retain completed configurations and checkpoint provenance. The baseline analysis exports tables, figures, and a status report. Only T4 outputs are used in the reported evaluation.

### Supplementary

The supplementary preparation uses the official VOC 2007 trainval and test membership lists. Run each of the selected model-resolution pairs for both seeds.

```bash
python code/supplementary/independent_dataset.py \
  --source "$ROOT/local/voc_raw" --dest "$ROOT/local/supplementary_data" \
  --out "$ROOT/local/supplementary_runs"

for config in YOLO11n:256 YOLO11n:768 YOLO11s:768; do
  model="${config%:*}"
  size="${config#*:}"
  for seed in 42 52; do
    python code/supplementary/train_supplement.py \
      --dataset "$ROOT/local/supplementary_data" \
      --output "$ROOT/local/supplementary_runs" \
      --model "$model" --size "$size" --seed "$seed"
    if [ "$seed" = 42 ]; then
      python code/supplementary/benchmark_supplement.py \
        --dataset "$ROOT/local/supplementary_data" \
        --output "$ROOT/local/supplementary_runs" \
        --model "$model" --size "$size"
    fi
  done
done

python code/supplementary/analyse_supplement.py \
  --output "$ROOT/local/supplementary_runs" \
  --dest "$ROOT/local/supplementary_analysis"
```

The supplementary training implementation uses a fixed batch size of four, AdamW, and a ten-epoch schedule. It evaluates validation-selected checkpoints through epochs 3 and 10 on the official test partition. FP16 accuracy and energy measurements use the seed-42 checkpoint, with matching FP32 comparisons. Power measurements include an idle baseline and timestamped samples; the paced benchmark records achieved throughput and missed deadlines.

## Results

The CSV files in `results/baseline/` and `results/supplementary/` are the numerical outputs of the executed experiments. They contain per-configuration detection results, repeated GPU measurements, test metrics, training histories, paired comparisons, and summary statistics. Standard deviations across inference repetitions and across training seeds describe different sources of variation and must be interpreted separately.

Model weights, full prediction files, and raw timestamped telemetry traces are not redistributed in this repository. Checkpoint and trace hashes in the exported tables identify the measured artifacts.
