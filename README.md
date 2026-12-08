# LEGO-Motion

**English** | [简体中文](README_zh-CN.md)

Official code for **LEGO-Motion: Learning-Enhanced Grids with Occupancy Instance Modeling for Class-Agnostic Motion Prediction** (IROS 2025).

[[Project page]](https://curryqka.github.io/LEGO-Motion/)
[[Paper (IEEE Xplore)]](https://ieeexplore.ieee.org/document/11246391)
[[arXiv]](https://arxiv.org/abs/2503.07367)
[[Weights (ModelScope)]](https://modelscope.cn/models/curryqka/LEGO-Motion)

<p align="center">
  <img src="docs/static/images/demo.gif" width="90%" alt="Motion prediction on nuScenes test scenes: ground truth (left) and LEGO-Motion (right)">
</p>
<p align="center"><sub>nuScenes test scenes with the released weights. Left: ground truth; right: LEGO-Motion. Streaks show motion over the next 1 s.</sub></p>

<p align="center">
  <img src="docs/static/images/overview.png" width="80%" alt="Overview of LEGO-Motion">
</p>

## Installation

```bash
conda create -n legomotion python=3.10 -y && conda activate legomotion
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick the wheel for your CUDA
pip install -e .
git clone https://github.com/merlresearch/MotionNet.git third_party/MotionNet
export PYTHONPATH=$PWD/third_party/MotionNet/nuscenes-devkit/python-sdk:$PYTHONPATH
```

## Data

Download nuScenes v1.0-trainval, then:

```bash
export LEGOMOTION_DATA=/path/to/legomotion_data
for s in train val test; do
  python tools/gen_data.py --nuscenes /path/to/nuscenes --split $s --savepath $LEGOMOTION_DATA/$s
done
python tools/flatten_eval_data.py $LEGOMOTION_DATA/val
python tools/flatten_eval_data.py $LEGOMOTION_DATA/test
```

## Evaluation

```bash
wget -P checkpoints https://github.com/curryqka/LEGO-Motion/releases/download/v1.0.0/legomotion_nuscenes.pth
# or: modelscope download --model curryqka/LEGO-Motion legomotion_nuscenes.pth --local_dir checkpoints
python tools/eval.py --ckpt checkpoints/legomotion_nuscenes.pth \
    --data-root $LEGOMOTION_DATA/test --split test --out-dir results/test
```

## Training

```bash
python tools/train.py --config configs/legomotion.yaml --run-dir work_dirs/legomotion
```

## Citation

```bibtex
@inproceedings{qian2025legomotion,
  author    = {Qian, Kangan and Miao, Jinyu and Luo, Ziang and Fu, Zheng and Li, Jinchen and Shi, Yining and Wang, Yunlong and Jiang, Kun and Yang, Mengmeng and Yang, Diange},
  title     = {LEGO-Motion: Learning-Enhanced Grids with Occupancy Instance Modeling for Class-Agnostic Motion Prediction},
  booktitle = {2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2025},
  pages     = {14178-14185},
  doi       = {10.1109/IROS60139.2025.11246391}
}
```

## License

Code derived from [MotionNet](https://github.com/merlresearch/MotionNet) is under AGPL-3.0-or-later; the rest is under
Apache-2.0 (see [LICENSE](LICENSE)). The released weights were trained on nuScenes and follow the
[nuScenes terms of use](https://www.nuscenes.org/terms-of-use).
