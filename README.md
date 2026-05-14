# Burst Image Quality Assessment

[![Paper](https://img.shields.io/badge/Paper-AAAI%202026-blue)](https://ojs.aaai.org/index.php/AAAI/article/view/37621)


Official implementation of **Burst Image Quality Assessment: A New Benchmark and Unified Framework for Multiple Downstream Tasks**.

This repository provides the training and evaluation code for **BQA**, a unified framework for burst image quality assessment across multiple downstream burst restoration tasks.

## Overview

Burst Image Quality Assessment aims to evaluate the quality of burst image sequences for downstream tasks such as burst super-resolution, HDR imaging, and other burst restoration scenarios.

This codebase includes:

- BQA training and testing pipeline
- Student quality assessment model
- Optional feature distillation from a frozen teacher
- Dataset  annotations for burst quality assessment experiments



## Data Preparation

Set the dataset root:

```bash
export BQA_DATA_ROOT=/path/to/your/datasets
```

Expected layout:

```text
$BQA_DATA_ROOT/
  Zurich-burst/
  BurstSR/
  HDR/
  SPAQ/
  Photo-Traige/
```

Dataset sources:


| Dataset folder | Dataset / resource | Link |
|----------------|--------------------|------|
| `Zurich-burst/` | Zurich / AIM RAW-to-RGB related burst data | [AIM 2019 RAW-to-RGB Challenge](https://data.vision.ee.ethz.ch/cvl/aim19/) |
| `BurstSR/` | BurstSR resources | [RBSR GitHub](https://github.com/ZcsrenlongZ/RBSR) |
| `HDR` | HDR+ Burst Photography Dataset | [HDR+ dataset](https://hdrplusdata.org/dataset.html) |
| `SPAQ/` | Smartphone Photography Attribute and Quality database | [SPAQ GitHub](https://github.com/h4nwei/SPAQ) |
| `Photo-Traige/` | Photo-Triage paper / resource | [Photo-Triage preprint](https://gfx.cs.princeton.edu/pubs/Chang_2016_ATF/chang2016-triage-preprint.pdf) |


The BQA annotation files are provided in this repository under:

```text
ann/<Dataset>/result_<down_model>.json
```

Please run all commands from the repository root.



## Training

```bash
python main.py \
  --data Zrch \
  --down_model EBSR \
  --cuda_device 0 \
  --epoch 200 \
  --log_root outputs
```

## Testing

```bash
python main.py \
  --data Zrch \
  --down_model EBSR \
  --mode test \
  --exp 0 \
  --cuda_device 0
```

`--exp` specifies the experiment folder under:

```text
outputs/<data>/<down_model>/exp<exp>/
```

## Main Options

| Option | Description |
|--------|-------------|
| `--data` | Dataset name |
| `--down_model` | Downstream restoration model |
| `--mode` | `train` or `test` |
| `--model` | Backbone: `swin`, `res`, or `vgg` |
| `--no_teacher` | Disable DBSR teacher distillation |
| `--cuda_device` | GPU index |
| `--epoch` | Number of training epochs |
| `--log_root` | Output directory |

For more options:

```bash
python main.py --help
```

## Citation

If you find this repository useful, please cite our paper:

```bibtex
@inproceedings{liang2026burst,
  title={Burst Image Quality Assessment: A New Benchmark and Unified Framework for Multiple Downstream Tasks},
  author={Liang, Xiaoye and Jiang, Lai and Qiao, Minglang and Guo, Yichen and Zhang, Yue and Deng, Xin and Li, Shengxi and Liu, Yufan and Xu, Mai},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={9},
  pages={6880--6888},
  year={2026}
}
```
