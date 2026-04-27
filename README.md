# BioSyn

**BioSynTT : Bio-Inspired Structured Reinforcement Learning for Musculoskeletal Table Tennis . [[Paper](https://doi.org/10.1109/TASE.2026.3672148)]**

---

## Overview

This repository is the official implementation of our paper published on IEEE Transactions on Automation Science and Engineering [**BioSyn**](https://doi.org/10.1109/TASE.2026.3672148) and the Second Place solution for [**2025 NeurIPS - MyoChallenge: Towards Human Athletic Intelligence**](https://sites.google.com/view/myosuite/myochallenge/myochallenge-2025) Table Tennis Track - Team BioSyn.

<p align="center">
  <img width="1020" height="467" alt="image" src="assets\overview.png" />
  <p align="center"><i>Overview of BioSynTT</i></p>
</p>
<p align="center">
  <img width="1020" height="330" alt="image" src="assets\method.jpg" />
  <p align="center"><i>Overview of BioSynGrasp</i></p>
</p>

---

## Installation

```bash
# 1. Create env 
conda create -n biosyn python=3.10
conda activate biosyn

# 2. Install dependencies (includes mjlab and mujoco-warp)
pip install stable-baseline3 sb3-contrib tensorboard myosuite
```

---

## Training

```bash
python main.py
```

## Citation

If you find this open source release useful, please reference in your paper:

```
@article{liu2026biosyngrasp,
  author={Liu, Siyuan and Jiang, Bo and Han, Lijun and Zhong, Shanlin and Song, Ci and Liu, Huaping and Chen, Jiahao},
  journal={IEEE Transactions on Automation Science and Engineering}, 
  title={BioSynGrasp: Bio-Inspired Structured Reinforcement Learning With Synergetic Exploration and Human Demonstration for Dexterous Grasping of Musculoskeletal Robot}, 
  year={2026},
  volume={23},
  number={},
  pages={6102-6116},
  keywords={Muscles;Robots;Musculoskeletal system;Robot kinematics;Hands;Grasping;Force;Reinforcement learning;Actuators;Dynamics;Musculoskeletal robot;grasp;reinforcement learning;human motion capture;muscle synergy},
  doi={10.1109/TASE.2026.3672148}}
```
