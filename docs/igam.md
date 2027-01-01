# 动态信息量引导的 IGAM 辅助分类

本实现保留当前 BCE、质量软标签、TaskAlignedAssigner、回归损失、Strip、HBS 和推理路径，
在正常分类分支上增加前景 IGAM 辅助损失。它属于论文机制的适配，并非直接替换原分类器。

## GPU 0 训练命令

```bash
python train.py \
  model=yolo26m.pt \
  data=train_data_add_mvrsd_shiprs_deldup_fsc_v5.pt/competition25_train_val.yaml \
  imgsz=640 \
  epochs=300 \
  batch=16 \
  workers=8 \
  device=0 \
  project=runs/competition25 \
  name=yolo26m-train-v5-igam \
  strip_reg=True \
  hbs=True \
  hbs_all_levels=True \
  hbs_gain=1.0 \
  igam=True \
  igam_gain=0.1 \
  igam_scale=30.0 \
  igam_margin=1.0 \
  igam_warmup_epochs=10 \
  igam_ramp_epochs=10
```

第 1–10 轮只收集统计，第 11–20 轮辅助权重从 0.01 逐渐增至 0.1，此后保持 0.1。
这些数值是首版实验设置，需要根据验证结果决定是否调整。

## 实现和约束

- 原始损失仍为 `a*L_o2m + (1-a)*L_o2o + a*hbs_gain*L_HBS`。
  新增 `a*L_IGAM_o2m + (1-a)*L_IGAM_o2o`，每个 IGAM 项已乘以当轮辅助权重。
- 使用分类塔最终 `1x1` 卷积之前的特征，以及该卷积已有的类别权重。
  辅助项做余弦分类，不使用分类 bias，不增加推理参数。
- 对每张图的每个匹配 GT，在全部尺度中选择一个原质量分数最高的位置；
  以此避免 one-to-many 的多个位置重复计算同一目标。辅助 CE 由原质量分数加权。
- one-to-many、one-to-one 及三个检测尺度各自维护信息量；不混合不同特征空间。
  原 HBS 损失保持原样，HBS 和验证路径均不收集 IGAM 特征，也不加入辅助损失。
- 从原始分类特征计算中心协方差；只有余弦分类时才归一化特征。
  在线合并均值和中心二阶矩，包含局部均值差的校正，不保存全部实例特征。
- 每类别/尺度需要至少 `max(igam_min_samples, feature_dim+1)` 个观测才能更新信息量。
  统计不足时跨 epoch 累积，并使用中性间隔；已有有效估计会保留到下一次有效更新。
  更新后清空该类别的待处理统计，以 EMA 平滑类别信息量。
- 全局协方差合并后应用论文特征值下限 `(1-sqrt(p/m))**2`，
  以 `sum(log1p(eigenvalues))/2/log(2)` 稳定计算信息量。
- 公式 (6) 的归一化分母按印刷定义使用有效类别信息量**总和**乘以类别数平方根，
  不将总和改为均值。尚未有效估计的类别与其他类别的间隔为零。
  有效类别全部覆盖数据类别时，就是完整类别集合的公式。
- `m_ij=max(0, log(I'_i/I'_j)/pi)`，真实类的间隔为零。
  倍数缩放后的间隔上限为 pi/2，角度增加到 pi 后饱和，避免余弦反向变化。
- 信息量以数据配置的全部 **25 个小类**为单位计算。船舰、飞机、发射车沿用现有 Race
  验证器的分组评估；没有增加大类分类目标或预先指定某大类必须得到更大间隔。
- DDP 在 epoch 末合并本轮的各 rank 统计，已合并的历史不会再次 all-reduce。
  首轮显存不足触发训练器重试时，会清空失败轮次的局部统计，保留已完成的历史。

## 参数和对照实验

| 参数                 | 默认值  | 含义                                               |
| -------------------- | ------- | -------------------------------------------------- |
| `igam`               | `False` | 开启分类特征收集和辅助训练                         |
| `igam_gain`          | `0.1`   | 最终辅助权重，不额外乘原 `cls` 权重                |
| `igam_scale`         | `30.0`  | 余弦 logits 缩放                                   |
| `igam_margin`        | `1.0`   | 信息量间隔倍数；0 为普通余弦辅助对照               |
| `igam_warmup_epochs` | `10`    | 只收集统计的初始轮数                               |
| `igam_ramp_epochs`   | `10`    | 辅助权重递增轮数；0 表示 warmup 后立即启用完整权重 |
| `igam_min_samples`   | `32`    | 最小观测数，还须满足 p+1                           |
| `igam_ema`           | `0.9`   | 旧信息量保留比例；0 表示直接使用最新有效估计       |

建议保持数据、种子、训练长度和评估阈值一致，比较：

1. `igam=False`：原始基线。
2. `igam=True igam_margin=0.0`：普通余弦辅助分类。
3. `igam=True igam_margin=1.0`：动态信息量引导的角度间隔。

`igam=True igam_gain=0.0` 可只收集统计，不加入辅助梯度。
关注 25 小类 AP、三个大类指标，以及相同召回率下的 Race FDR。

## 日志和恢复

`train/igam_loss` 为已乘当轮 gain 和双分支权重、未乘 batch size 的辅助损失。
warmup 期间为 0 是预期现象；`val/igam_loss` 始终为 0。
每轮会输出两个分支的有效类别数 `ready_classes_by_level`、最大间隔和下一轮 gain。

训练 checkpoint 将信息量、待更新统计、有效类别标记和 epoch 进度存入独立的 FP32 `igam_state`，
正常 resume 和 NaN 恢复均恢复这些状态。推理模型不携带这些统计缓存。
训练结束执行原项目的 optimizer stripping 时，同时移除 `igam_state`。
如需保留可继续训练的周期 checkpoint，可加 `save_period=10`。

第一版支持标准 Detect，要求 `compile=False`，暂不与知识蒸馏组合。
预测输出、置信度计算与导出检测路径保持原有形式。

## 检查

```bash
python -m unittest tests.test_igam -v
```

测试不下载权重或数据，覆盖数值公式、统计合并、动态间隔、混合精度、双分支梯度、
HBS/验证隔离、恢复训练、重试统计清理以及其他检测头的兼容性。
