# Validation results

[Home](../README.md) · [Installation](INSTALLATION.md) · [Model compatibility](MODEL_COMPATIBILITY.md) · [FAQ](FAQ.md)

These results cover specific Windows configurations and synthetic inputs.
Use **R** in the workflow menu to [check your installation](INSTALLATION.md#verify-the-installation).

## Windows setup and workflow

| Configuration | Checks completed |
| --- | --- |
| Windows 11 x64, `cpu-gui` | First setup from a clean source tree. Two standard Windows accounts could run the installed tools offline. All 23 required checks passed for each account. CUDA and `nvidia-smi` were unavailable in this environment. |
| CPU workflow | Quick96 trained, saved and resumed in a new process. Merging produced two frames and two nonempty masks. FFprobe confirmed two MP4 files with matching frame counts and frame rates. Only the result contained audio. |
| Windows x64, `cuda-gui` | First setup with the NVIDIA option, CUDA device detection, environment verification and short Quick96 and SAEHD training sessions with save and resume. |

## SAEHD training on CUDA

A GeForce RTX 4090 ran PyTorch `2.14.0+cu130` with CUDA 13.0. Each side
had 32 synthetic aligned faces. All three sessions used 256 × 256 resolution
and a batch size of 8.

| Session | Time | New iterations | Final iteration | Median per step | 95th percentile |
| --- | ---: | ---: | ---: | ---: | ---: |
| `liae-ud` | 6 hours | 115,757 | 115,757 | 183 ms | 193 ms |
| `liae-ud` resumed | 10 minutes | 2,837 | 118,594 | 193 ms | 274 ms |
| `df-ud` from scratch | 10 minutes | 2,100 | 2,100 | 195 ms | 383 ms |

The six-hour session completed 16 saves and three backups. The first and
last tenths of that session each had a median step time of 185 ms. Measured
CUDA memory allocation and reservation stayed stable after warm-up. The
shorter sessions showed more variation in step time.

The resumed process retained all 115,757 earlier loss entries and updated
the model and optimizer. Loss values stayed finite in all three sessions.
The resumed `liae-ud` model produced three merged frames with masks and
a DFM export that passed the ONNX model checker.

## What the results cover

The runs check installation, training continuity and output creation.
The six-hour result applies to `liae-ud` at the settings above. Other GPUs,
resolutions, batch sizes and datasets can change performance. Assess visual
quality on representative footage and test exported files in the intended
DFM application.
