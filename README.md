# HRCL: Head-Routed Complementary Learning

Official code for the paper **"Improving Multimodal Learning via Head-Routed Complementary Learning"**.

HRCL addresses *unimodal logit veto* in additive late-fusion multimodal learning: an overconfident
wrong branch can override a correct partner branch at the shared linear readout. HRCL combines three
components, all acting on the standard concat late-fusion decomposition
`s_f = s_a + s_v − b` with a shared classifier `(W, b)`:

| Component | Paper name | Flags |
|---|---|---|
| UR | Unimodal Regularization | `--gamma 4` (warm-up: applied for epoch > `--start 5`) |
| CCS | Contextual Complementary Supervision | `--ced --ced_start 5` (error routing); `--ced_ctx_wrong` adds the stop-gradient fused-context wrong-branch loss |
| HRSR | Head-Routed Scale Regularization | `--ced_lsh 0.05 --ced_lsh_rho 1.0` (loser-abstention + batch-equilibrium hinge); `--ced_head_only` routes its gradient only to the shared readout head |

Without `--ced_head_only`, the same scale hinge updates the full network (the **Full-SR** ablation).

## Repository structure

```
HRCL/
├── train.py               # training (UR / CCS / HRSR code paths only)
├── evaluate.py            # full-test protocol: Acc, macro F1, diagnostics, McNemar
├── dataset/               # CREMA-D / Kinetics-Sounds / AVE loaders + split files
├── models/                # ResNet-18 encoders + shared-weight concat readout
├── utils/                 # seeding and initialization
└── scripts/               # one script per paper experiment (3 datasets x ablation lanes)
```

## Installation

```bash
conda create -n hrcl python=3.10 -y
conda activate hrcl
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.8.0 (CUDA 12.8), torchvision 0.23.0, librosa 1.0.0,
numpy 2.3.2, scipy 1.18.0. A single GPU (>= 16 GB) is sufficient for all three datasets.

## Data preparation

Follow the data preparation of the upstream [ARL repository](https://github.com/shicaiwei123/ICCV2025-ARL)
and place the datasets under `train_test_data/` at the repository root:

```
train_test_data/
├── CREMA-D/
│   ├── AudioWAV/*.wav                 # 22050 Hz audio waveforms
│   └── Image-01-FPS/<video_id>/*.jpg  # extracted frames
├── kinect_sound/
│   ├── audio/{train,test}/<class>/*.wav
│   └── visual/{train_img,val_img}/Image-01-FPS/<class>/*.jpg
└── AVE_Dataset/
    ├── Audio-1004-SE/*.pkl            # precomputed audio spectrograms
    ├── Image-01-FPS-SE/<video_id>/*.jpg
    └── {trainSet,valSet,testSet}.txt  # copy from dataset/data/AVE/
```

The exact split files used in the paper are included in this repository:

- CREMA-D: `dataset/data/CREMAD/{train,test}.csv`
- Kinetics-Sounds: `dataset/data/KineticSound/class.txt` (34 classes)
- AVE: `dataset/data/AVE/{trainSet,valSet,testSet}.txt` — copy these three files into
  `train_test_data/AVE_Dataset/` before training.

Dataset sizes used in the paper: CREMA-D 6,698 train / 744 test (6 classes);
Kinetics-Sounds 23,183 train / 1,633 test (34 classes); AVE 3,311 train / 401 val / 402 test (28 classes).

## Training

Each script trains one paper experiment (seed 0, 100 epochs, batch 64, SGD lr 1e-3,
momentum 0.9, weight decay 1e-4, MultiStepLR decay 0.1 at epoch 70) and then evaluates it:

```bash
# Full HRCL on the three datasets
bash scripts/cremad_hrcl.sh
bash scripts/ks_hrcl.sh
bash scripts/ave_hrcl.sh

# Ablation lanes (Table II) — one script per dataset and setting
bash scripts/cremad_concat.sh   # Concatenation baseline (gamma=1, no CED)
bash scripts/cremad_ur.sh       # UR only
bash scripts/cremad_ur_ccs.sh   # UR + CCS
bash scripts/cremad_full_sr.sh  # UR + CCS + Full-SR (hinge on the full network)
bash scripts/cremad_hrcl.sh     # UR + CCS + HRSR (full HRCL)

# Kinetics-Sounds (Full-SR is not reported in Table II, marked "—")
bash scripts/ks_concat.sh
bash scripts/ks_ur.sh
bash scripts/ks_ur_ccs.sh
bash scripts/ks_hrcl.sh

# AVE
bash scripts/ave_concat.sh
bash scripts/ave_ur.sh
bash scripts/ave_ur_ccs.sh
bash scripts/ave_full_sr.sh
bash scripts/ave_hrcl.sh
```

**Table II lane mapping.** `concat` uses `--gamma 1` with no `--ced` flag; `ur` uses `--gamma 4`;
`ur_ccs` uses `--gamma 4 --ced --ced_start 5`; `full_sr` adds
`--ced_ctx_wrong --ced_lsh 0.05` without `--ced_head_only`; `hrcl` adds
`--ced_ctx_wrong --ced_lsh 0.05 --ced_head_only`. The Concatenation numbers in Table II are
cited from ARL [5]; the `*_concat.sh` scripts are provided so the row can also be trained from
scratch with this repository.

Note on the UR+CCS row: the original runs logged for that row used `--ced --ced_start 5`
(without `--ced_ctx_wrong`), while `--ced_ctx_wrong` is enabled in the `full_sr` and `hrcl`
lanes. The scripts reproduce those original runs exactly.

Equivalently, the full HRCL run on CREMA-D is:

```bash
python train.py --ckpt_path outputs/CREMAD_hrcl \
  --modality full --dataset CREMAD --num_frame 1 --use_video_frames 3 --fps 1 \
  --batch_size 64 --gpu_ids 0 --modulation Normal --train --gamma 4 --T 8.0 \
  --keep_best_only --epochs 100 --random_seed 0 \
  --ced --ced_start 5 --ced_lsh 0.05 --ced_ctx_wrong --ced_head_only
```

(`--T` is a checkpoint-naming tag only: 8.0 for CREMA-D, 4.0 for KS/AVE.)

## Evaluation

```bash
python evaluate.py --pattern CREMAD_hrcl --dataset CREMAD --frames 3 --batch_size 16 --save
```

reports audio/visual/fused Accuracy, macro F1, the logit-norm ratio `r`, `P(>=1)`,
the labelled alpha oracle (reference only) and the last-10-epoch training accuracy, and caches
per-sample logits under `outputs/cache/`. Two runs are compared with the exact two-sided
binomial McNemar test used in the paper:

```bash
python evaluate.py --compare outputs/cache/CREMAD_ur_ccs.npz outputs/cache/CREMAD_hrcl.npz
```

**Macro F1 convention.** Macro F1 is averaged over *all* dataset classes (6 / 34 / 28);
classes absent from the test split contribute F1 = 0. This matters for Kinetics-Sounds.

## Results

Accuracy / macro F1 (%) on the full test sets, seed 0:

| Setting | CREMA-D | Kinetics-Sounds | AVE |
|---|---|---|---|
| Concatenation (cited from ARL) | 58.83 / 59.43 | 64.97 / 65.21 | 66.15 / 62.46 |
| UR | 74.73 / 75.26 | 77.83 / 75.26 | 72.64 / 68.86 |
| UR + CCS | 76.88 / 77.55 | 79.61 / 77.03 | 72.64 / 68.55 |
| UR + CCS + Full-SR | 79.03 / 79.90 | — | 71.64 / 68.31 |
| **HRCL (UR + CCS + HRSR)** | **80.38 / 80.94** | **79.12 / 76.60** | **73.13 / 69.43** |

Comparison with existing modulation/regularization methods (numbers cited from the ARL paper):
ARL reaches 76.61 / 77.14 on CREMA-D, 74.28 / 74.03 on Kinetics-Sounds and 72.89 / 68.04 on AVE.

## Citation

If you find this code useful, please cite:

```bibtex
@article{fan2026hrcl,
  title   = {Improving Multimodal Learning via Head-Routed Complementary Learning},
  author  = {Fan, Kenan and Wang, Jiale and Xian, Manbin and Luo, Wenbo and Ruan, Jingyi and Zhu, Xiaolin},
  year    = {2026},
  note    = {Manuscript under review}
}
```

## Acknowledgments

This code is built on the official [ARL implementation](https://github.com/shicaiwei123/ICCV2025-ARL)
(ICCV 2025, GeWu-Lab). We thank the authors for releasing their code. The dataset loaders,
ResNet encoders and the shared-weight concat readout follow the upstream code base; the training
script here is reduced to the code paths used in the HRCL paper.

## License

MIT (inherited from the upstream ARL repository). See [LICENSE](LICENSE).
