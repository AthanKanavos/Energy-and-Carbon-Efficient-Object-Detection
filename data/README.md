# Dataset Partitions

The dataset is PASCAL VOC 2007, comprising 9,963 annotated images from the official trainval and test archives.

## Baseline

The baseline preparation script sorts the combined image identifiers, applies a deterministic shuffle using seed 42, and partitions the images into 7,970 training and 1,993 validation images. Both partitions are recorded in the generated `split_manifest.csv`, together with image and annotation SHA-256 checksums.

## Supplementary

The supplementary preparation script maintains the official VOC 2007 test membership (4,952 images) and partitions the 5,011 official trainval images with a deterministic 80/20 split using seed 42. A fixed subset of 600 test images, sampled using seed 2026, is used for paired energy profiling.

The supplementary test images are held out from supplementary training and checkpoint selection; some may have appeared in the earlier combined-corpus baseline.

## Verification

The following SHA-256 checksums identify the manifests corresponding to the reported measurements. After running the data preparation scripts, compare the generated manifest files with these values. The exact manifests used for the reported experiments are included in this directory.

| Manifest | SHA-256 |
| --- | --- |
| [Baseline split](baseline_split_manifest.csv) | `702646bf63393c06563e35095004396025adc04a3ead134eaded4ee177818f67` |
| [Supplementary split](supplementary_split_manifest.csv) | `29df7ac9ab752203e5bc8ccb176aecf85b32721e0469f4b3c8b00e13f841daaa` |
| [Supplementary profiling image IDs](profile_image_ids.csv) | `2ad88324d40810f23e77b4f6cc290de3d8275a34d82b197cb34025c394b785d7` |

The baseline and supplementary manifests contain the same 9,963 image identifiers and identical image and annotation checksums. The 600 profiling image identifiers are a subset of the supplementary test partition.
