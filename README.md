# OSR-3DSG: Scene-Level Orthogonal Spectral Anchoring (SOSA) for 3D Scene Graph Pretraining

本仓库包含当前最新版本 **场景级正交谱锚定（Scene-Level Orthogonal Spectral Anchoring, SOSA）** 自监督 3D 场景图预训练方案的完整可运行代码、配置、方法理论文档及训练日志（不含模型权重 `.pt` 文件）。

---

## 1. 核心思想与方法

在 3D 场景图的 **GNN（MMG）+ EMA-JEPA** 联合嵌入预训练中，图消息传递的低通收缩偏置与 EMA 目标同步容易形成正反馈闭环，诱发**错误自洽（False Self-Consistency / Self-Reinforcing Oversmoothing）**。

本方案不引入任何额外参数（`0`）与额外损失项（`0`），仅重构 GNN 前后特征（pre-GNN 锚点 $X_s$ 与原始 post-GNN 输出 $P_s$）的融合算子（见 `src/model/model_utils/network_MMG.py::_spectral_anchor_transport`，对应配置 `MMG_RESIDUAL_MODE: "spectral_anchor"`）：

1. **未掩码集合上的场景级直流–交流谱分解**：利用场景完全图中心化投影算子 $J_s = I_{n_s} - \frac{1}{n_s}\mathbf{1}\mathbf{1}^\top$，
   $$\tilde{X}_s = J_s X_s = X_s - \mathbf{1}\bar{x}_s^\top, \qquad \tilde{P}_s = J_s P_s = P_s - \mathbf{1}\bar{p}_s^\top$$
2. **冻结锚点参考框下的 Hilbert 子空间正交投影（Gram–Schmidt on $\mathcal{V}_0^\perp$）**：
   $$\tilde{X}_s^{\mathrm{ref}} = \mathrm{sg}(\tilde{X}_s), \qquad \tilde{P}_s^\perp = \tilde{P}_s - \frac{\langle \tilde{P}_s, \tilde{X}_s^{\mathrm{ref}}\rangle_F}{\|\tilde{X}_s^{\mathrm{ref}}\|_F^2 + \varepsilon}\,\tilde{X}_s^{\mathrm{ref}}$$
3. **谱能量匹配与有界正交测地线旋转**（$\theta = \theta_{\max}\sigma(\psi)$，节点 $\theta_{\max}=0.1$，边 $\theta_{\max}=0.2$，初值 $0.05$）：
   $$\hat{\Delta}_s = \frac{\|\tilde{X}_s^{\mathrm{ref}}\|_F}{\sqrt{\|\tilde{P}_s^\perp\|_F^2 + \varepsilon}}\,\tilde{P}_s^\perp, \qquad Z_s^{\mathrm{raw}} = \mathbf{1}\bar{x}_s^\top + \cos(\theta)\,\tilde{X}_s + \sin(\theta)\,\hat{\Delta}_s, \qquad Z_s = \mathrm{LayerNorm}(Z_s^{\mathrm{raw}})$$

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
│   └── config.json                                     # 当前 SOSA V2 预训练配置 (spectral_anchor)
├── scripts/
│   ├── env.sh                                          # 环境与数据集路径配置（运行前请按本地路径修改）
│   ├── launch.sh                                       # 从零启动 SOSA 预训练
│   └── resume.sh                                       # 从 latest.pt 断点续训
├── src/
│   ├── model/
│   │   ├── model_utils/network_MMG.py                  # SOSA 核心融合算子 (_spectral_anchor_transport)
│   │   ├── pointMAE/ & pointMAE_scene_encoder.py       # Point-MAE 物体点云编码器
│   │   └── relation_grounding.py                       # GroundedRelationHead 关系几何编码器
│   ├── pretrain/
│   │   ├── ctarm_ibot.py                               # 互补掩码 JEPA + VICReg 预训练框架
│   │   └── ...                                         # 采样、掩码、GPU 聚类探针与精度工具
│   ├── dataset/                                        # 3DSSG + Audited ScanNet 混合数据集加载
│   └── utils/                                          # 配置与评估工具
├── tools/
│   ├── pretrain_ctarm_ibot.py                          # 主训练入口与在线聚类探针
│   └── weight_io.py                                    # 权重读写工具
├── docs/
│   └── Scene_Level_Orthogonal_Spectral_Anchoring_Method.pdf  # 完整方法详解、算法伪代码与五条命题证明
└── logs/
    └── sosa_v2/                                        # 当前 SOSA V2 运行日志（不含任何 .pt 权重）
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

> 核心训练超参：`Point-MAE`（from scratch）+ `GroundedRelationHead`（24 anchors）+ 2 层 `MMG`（`MMG_RESIDUAL_MODE="spectral_anchor"`），`batch_size=32`，`accum_steps=4`，`bf16`，`lr=1e-3`，`seed=2020`。

---

## 4. 核心控制变量对比结果（3DSSG + Audited ScanNet）

在完全相同的骨架、数据、掩码、损失权重、参数量（`11,078,602`）与随机种子下（在线探针关闭融合残差，直接评估原始 post-MMG 表征）：

| 方法 | 综合 `selection_score` (Ep 50 / 峰值) | Object Post-MMG NMI (Ep 50 / 峰值) | Object Post-MMG 有效秩 (Ep 50 / Ep 60) | Edge Post-MMG NMI (Ep 50) | Teacher Object Cosine ↓ (Ep 50) | Same-Scene Shuffle Gap ↑ (Ep 50) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TSSA** | 0.2849 / 0.2928 (@48) | 0.5073 / 0.5077 (@48) | 4.6 / — | 0.3526 | 0.5160 | 0.1157 |
| **ARAP** | 0.2973 / 0.3068 (@59) | 0.5318 / 0.5374 (@67) | 4.5 / 5.3 | 0.3850 | 0.2206 | 0.2372 |
| **SOSA（本仓库）** | **0.3068 / 0.3148 (@49)** | **0.5583 / 0.5592 (@63)** | **16.1 / 19.4** | **0.3859** | **0.1298** | **0.3251** |

- 在 Ep 1–60 同期对比中，SOSA 在综合评分上 **48/60** 轮胜出 ARAP，在物体语义聚类 NMI 上 **54/60** 轮胜出 ARAP，原始 post-MMG 有效秩提升 **3.7×**，Teacher 物体目标余弦坍缩度降低 **~40%**。
