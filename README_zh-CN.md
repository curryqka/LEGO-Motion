# LEGO-Motion

[English](README.md) | **简体中文**

**LEGO-Motion: Learning-Enhanced Grids with Occupancy Instance Modeling for Class-Agnostic Motion Prediction**（IROS 2025）官方代码。

[[项目主页]](https://curryqka.github.io/LEGO-Motion/?lang=zh)
[[论文 (IEEE Xplore)]](https://ieeexplore.ieee.org/document/11246391)
[[arXiv]](https://arxiv.org/abs/2503.07367)
[[模型权重 (ModelScope)]](https://modelscope.cn/models/curryqka/LEGO-Motion)

<p align="center">
  <img src="docs/static/images/demo.gif" width="90%" alt="nuScenes 测试场景上的运动预测：左为真值，右为 LEGO-Motion">
</p>
<p align="center"><sub>使用发布的权重在 nuScenes 测试场景上的结果。左：真值；右：LEGO-Motion。拖尾表示未来 1 秒的运动。</sub></p>

<p align="center">
  <img src="docs/static/images/overview.png" width="80%" alt="LEGO-Motion 方法概览">
</p>

## 实验结果

nuScenes 测试集上的运动预测：未来 1 秒位移的 L2 误差（米），越低越好；加粗表示优于不加 LEGO-Motion 的同一骨干网络。

| 方法 | 骨干网络 | 静止 均值 | 速度 ≤ 5 m/s 均值 | 速度 ≤ 5 m/s 中位数 | 速度 > 5 m/s 均值 | 速度 > 5 m/s 中位数 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| MotionNet | STPN | 0.0239 | 0.2467 | 0.0961 | 1.0109 | 0.6994 |
| **LEGO-Motion** | STPN | **0.0228** | **0.2294** | **0.0946** | **0.9373** | **0.6242** |
| ST-Transformer | STT | 0.0214 | 0.2426 | 0.0957 | 1.0504 | 0.7247 |
| **LEGO-Motion** | STT | **0.0207** | **0.2311** | 0.0964 | **0.9887** | **0.6744** |
| STI | STI | 0.0244 | 0.2375 | 0.0950 | 0.9078 | 0.6262 |
| **LEGO-Motion** | STI | **0.0235** | **0.2268** | **0.0928** | **0.8614** | **0.5329** |

使用 STPN 骨干网络时，LEGO-Motion 参数量 8.1M，在单张 RTX 3090 上推理 21 ms，栅格分类 OA 95.6%、MCA 73.4%。更多表格见[项目主页](https://curryqka.github.io/LEGO-Motion/?lang=zh#results)。

## 安装

```bash
conda create -n legomotion python=3.10 -y && conda activate legomotion
pip install torch --index-url https://download.pytorch.org/whl/cu121   # 按你的 CUDA 版本选择
pip install -e .
git clone https://github.com/merlresearch/MotionNet.git third_party/MotionNet
export PYTHONPATH=$PWD/third_party/MotionNet/nuscenes-devkit/python-sdk:$PYTHONPATH
```

## 数据

下载 nuScenes v1.0-trainval，然后运行：

```bash
export LEGOMOTION_DATA=/path/to/legomotion_data
for s in train val test; do
  python tools/gen_data.py --nuscenes /path/to/nuscenes --split $s --savepath $LEGOMOTION_DATA/$s
done
python tools/flatten_eval_data.py $LEGOMOTION_DATA/val
python tools/flatten_eval_data.py $LEGOMOTION_DATA/test
```

## 评测

```bash
wget -P checkpoints https://github.com/curryqka/LEGO-Motion/releases/download/v1.0.0/legomotion_nuscenes.pth
# 或从 ModelScope 下载：modelscope download --model curryqka/LEGO-Motion legomotion_nuscenes.pth --local_dir checkpoints
python tools/eval.py --ckpt checkpoints/legomotion_nuscenes.pth \
    --data-root $LEGOMOTION_DATA/test --split test --out-dir results/test
```

## 训练

```bash
python tools/train.py --config configs/legomotion.yaml --run-dir work_dirs/legomotion
```

## 引用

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

## 许可证

源自 [MotionNet](https://github.com/merlresearch/MotionNet) 的代码采用 AGPL-3.0-or-later，其余代码采用
Apache-2.0（见 [LICENSE](LICENSE)）。发布的权重基于 nuScenes 训练，使用时须遵守
[nuScenes 使用条款](https://www.nuscenes.org/terms-of-use)。
