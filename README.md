# OSR-3DSG: Scene-Level Orthogonal Spectral Anchoring (SOSA) for 3D Scene Graph Pretraining

本仓库包含当前最佳完整版本 **SOSA V5b**（**有界黄金区正交谱锚定 + Ep-1 Sinkhorn-Knopp 最优传输 DINO + Point-MAE 在线局部 PCA 法向量 + 单位球面锥漂移锚定**）自监督 3D 场景图预训练方案的完整可运行代码、配置、方法理论文档、V1–V4 复盘报告及训练日志（不含模型权重 `.pt` 文件）。

---

## 1. 核心思想与方法（Target-Space Spectral Anchoring）

在 3D 场景图的 **GNN（MMG）+ EMA-JEPA** 联合嵌入预训练中，图消息传递的低通收缩偏置与 EMA 目标同步容易形成正反馈闭环，诱发**错误自洽（False Self-Consistency / Self-Reinforcing Oversmoothing）**与中后期坍塌。

### 1.1 场景级正交谱锚定算子（SOSA）
重构 GNN 前后特征（pre-GNN 几何锚点 $X_s$ 与原始 post-GNN 输出 $P_s$）的融合算子（见 `src/model/model_utils/network_MMG.py::_spectral_anchor_transport`，配置 `MMG_RESIDUAL_MODE: "spectral_anchor"`）：

1. **未掩码集合上的场景级直流–交流谱分解**：利用场景完全图中心化投影算子 $J_s = I_{n_s} - \frac{1}{n_s}\mathbf{1}\mathbf{1}^\top$，
   $$\tilde{X}_s = J_s X_s = X_s - \mathbf{1}\bar{x}_s^\top, \qquad \tilde{P}_s = J_s P_s = P_s - \mathbf{1}\bar{p}_s^\top$$
2. **冻结锚点参考框下的 Hilbert 子空间正交投影（Gram–Schmidt on $\mathcal{V}_0^\perp$）**：
   $$\tilde{X}_s^{\mathrm{ref}} = \mathrm{sg}(\tilde{X}_s), \qquad \tilde{P}_s^\perp = \tilde{P}_s - \frac{\langle \tilde{P}_s, \tilde{X}_s^{\mathrm{ref}}\rangle_F}{\|\tilde{X}_s^{\mathrm{ref}}\|_F^2 + \varepsilon}\,\tilde{X}_s^{\mathrm{ref}}$$
3. **谱能量匹配与有界正交测地线旋转**：
   $$\hat{\Delta}_s = \frac{\|\tilde{X}_s^{\mathrm{ref}}\|_F}{\sqrt{\|\tilde{P}_s^\perp\|_F^2 + \varepsilon}}\,\tilde{P}_s^\perp, \qquad Z_s^{\mathrm{raw}} = \mathbf{1}\bar{x}_s^\top + \cos(\theta)\,\tilde{X}_s + \sin(\theta)\,\hat{\Delta}_s, \qquad Z_s = \mathrm{LayerNorm}(Z_s^{\mathrm{raw}})$$

### 1.2 SOSA V5b 核心升级（零坍塌、全 120 Epoch 稳定收敛、零改下游）
- **有界黄金区 SOSA 调度**（`spectral_anchor_schedule`）：Ep 1–80 平滑旋转 `0.08 → 0.18`（节点）/ `0.25`（边）并严格封顶（$\theta \le 0.25$），彻底阻断大角度 $\theta > 0.35$ 引发的 GNN 自指漂移；
- **Ep-1 Sinkhorn-Knopp 最优传输 DINO**（`dino_teacher_norm: "sinkhorn"`, `3 iters`, 恒温 `0.075`, `dino_schedule: null`）：从第 1 轮即与 5-epoch LR warmup 同步起步，消除中途切换目标冲突与长尾原型饥饿（120 epoch 全程物体/边原型活跃度 **100% / 100%**）；
- **在线 GPU 局部 PCA 表面法向量**（`POINT_MAE_PATCH_NORMALS: true`, `USE_NORMAL: false`, `USE_RGB: false`）：在 Point-MAE 的 32-pt KNN patch 内以 FP32 实时计算朝外定向单位法向量 $(n_x,n_y,n_z)$ 并拼入 `Encoder(in_chans=6)` 与 `pos_embed(6→384)`，天然兼容 3DSSG、ScanNet 与标准 3 通道 XYZ 下游输入；
- **3D Block-Mask 信息瓶颈 + 单位球面锥漂移锚定 + 匹配学习率地平线**：`block` 连续块遮挡 `[0.55, 0.30]`、`obj_mask=[0.0, 0.2]`、`raw_mean_anchor=0.1`、`lr=6e-4`、`mmg_lr_scale=0.25`、`120` epoch 余弦退火。

### 五条理论性质（详见 `docs/Scene_Level_Orthogonal_Spectral_Anchoring_Method.pdf`）
- **精确直流模态锚定**：$\Pi_0(Z_s^{\mathrm{raw}}) \equiv \Pi_0(X_s)$，对 GNN 任意场景常平移完全不变；
- **精确场景内谱能量等距与总范数守恒**：$\|J_s Z_s^{\mathrm{raw}}\|_F \equiv \|J_s X_s\|_F$ 且 $\|Z_s^{\mathrm{raw}}\|_F \equiv \|X_s\|_F$；
- **有界子空间扰动**：$\cos\angle_F(J_s Z_s^{\mathrm{raw}}, J_s X_s) = \cos(\theta) \ge \cos(\theta_{\max})$；
- **有向边反对称性无损保持**：反对称方向分量满足 $J_s H_s^- = H_s^-$，杜绝无向线图平滑破坏方向关系；
- **解耦锚点梯度动力学**：$O(ND)$ 线性复杂度，前端编码器梯度零噪声污染，同时以尺度自适应正交梯度打破 GNN 节点分支的低秩残差掩护。

---

## 2. 目录结构

```text
OSR-3DSG/
├── README.md
├── configs/
│   ├── base.json                                       # 骨干与数据集基础配置
│   └── config.json                                     # 当前 SOSA V5b 预训练配置
├── scripts/
│   ├── env.sh                                          # 环境与数据集路径配置（运行前请按本地路径修改）
│   ├── launch.sh                                       # 从零启动 SOSA 预训练
│   └── resume.sh                                       # 从 latest.pt 断点续训
├── src/
│   ├── model/
│   │   ├── model_utils/network_MMG.py                  # SOSA 核心融合算子 (_spectral_anchor_transport)
│   │   ├── pointMAE/ & pointMAE_scene_encoder.py       # Point-MAE 物体点云编码器（含在线局部 PCA 法向量）
│   │   └── relation_grounding.py                       # GroundedRelationHead 关系几何编码器
│   ├── pretrain/
│   │   ├── ctarm_ibot.py                               # 互补掩码 JEPA + Sinkhorn-DINO + VICReg + Cone Anchor
│   │   └── training_schedule.py                        # 有界 SOSA 角度调度与学习率调度
│   ├── dataset/                                        # 3DSSG + Audited ScanNet 混合数据集加载
│   └── utils/                                          # 配置与评估工具
├── tools/
│   ├── pretrain_ctarm_ibot.py                          # 主训练入口与在线聚类探针
│   └── weight_io.py                                    # 权重读写工具
├── docs/
│   ├── Scene_Level_Orthogonal_Spectral_Anchoring_Method.pdf  # SOSA 完整方法论与五条命题证明
│   └── SOSA_Pretraining_Forensic_Report_V1_to_V4.pdf         # V1–V4 迭代复盘与坍塌机理诊断报告
└── logs/
    ├── sosa_v2/                                        # SOSA V2 历史对照日志
    └── sosa_v5b/                                       # 当前最佳 SOSA V5b 全 120 epoch 运行日志（不含 .pt 权重）
```

---

## 3. 快速开始

1. **配置本地环境与数据路径**：修改 `scripts/env.sh` 中的 `CUDA_HOME`、`MVIL_3DSSG_ROOT`、`MVIL_3RSCAN_ROOT`、`MVIL_3DSSG_FILES` 及 `configs/base.json` 中的 `dataset.root` / `dataset.selection`。
2. **启动预训练**：
   ```bash
   chmod +x scripts/launch.sh scripts/resume.sh
   ./scripts/launch.sh
   ```
3. **断点续训**：
   ```bash
   ./scripts/resume.sh
   ```

> SOSA V5b 核心超参：`Point-MAE`（from scratch + 在线局部 PCA 法向量）+ `GroundedRelationHead`（24 anchors）+ 2 层 `MMG`（`MMG_RESIDUAL_MODE="spectral_anchor"`, $\theta: 0.08 \to 0.18/0.25$），`batch_size=32`，`accum_steps=4`，`bf16`，`lr=6e-4`，`mmg_lr_scale=0.25`，`120` epochs，`seed=2020`。

---

## 4. 关键版本对比结果（3DSSG + Audited ScanNet，在线探针关闭融合残差评估纯 post-MMG）

| 方法 | 综合 `selection` (峰→终) | Object Post-MMG NMI (峰→终) | Edge Post-MMG NMI (峰→终) | Direction NMI (峰→终) | `Point-MAE 768` LinCV | `obj_pre` LinCV | `obj_post` LinCV | 原型活跃度 (Obj/Edge) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TSSA (B0)** | `0.2928` (@48) | `0.5077` (@48) | `0.3526` | `0.2529` | — | — | — | — |
| **ARAP (B1)** | `0.3068` (@59) | `0.5374` (@67) | `0.3850` | `0.3090` | — | — | — | — |
| **SOSA V2** | `0.3148 → 0.2824` | `0.5592 → 0.5528` | `0.3898 → 0.3480` | `0.3706 → 0.2479` | — | — | — | 无 DINO |
| **SOSA V3** | `0.3088 → 0.3006` | `0.5614 → 0.5593` | `0.4051 → 0.3913` | `0.2682 → 0.1575` | `48.09%` | `60.42%` | `64.95%` | 衰落 |
| **SOSA V4** | `0.3109 → 0.2778` | `0.5550 → 0.5212` | `0.4053 → 0.3574` | `0.3517 → 0.2354` | `49.93%` | `60.59%` | `64.93%` | `63% / 48%` |
| **SOSA V5b（当前）** | **`0.3192` → `0.3015`** | **`0.5633` → `0.5481`** | **`0.4153` → `0.3966`** | **`0.4071` → `0.2939`** | **`53.75%`** | **`63.82%`** | **`65.86%`** | **`100% / 100%`** |

- **SOSA V5b 刷新 4 项在线聚类历史最高纪录**（`selection=0.3192`、`obj_post=0.5633`、`edge_post=0.4153`、`dir=0.4071`），同时在 120 epoch 全程零原型饥饿（`100% / 100%`）、零中后期坍塌；
- 底层可迁移线性判别力持续增长至 Ep 120：`Point-MAE 768D` 5-fold LinCV 达 **`53.75%`**（较 V3/V4 提升 **`+3.8% ~ +5.7%`**），`obj_pre` 达 **`63.82%`**，`obj_post` 达 **`65.86%`**。
