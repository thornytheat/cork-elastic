# 系统架构设计 (`cork_elastic`)

## 1. 背景与工程目标

天然软木栓皮在采剥后需经历沸水蒸煮（脱除单宁、软化木栓质胞壁）和多压机液压成型。成型压块经 24 小时卸压后的回弹恢复率（`rebound_pct`）直接决定软木塞与隔振板材的成品等级。实际产线中，多条压机产线异步上报料块测量数据，存在以下典型工程难题：

1. **多压机并发分片与乱序到达**：不同压机（`PL-01`、`PL-02`、`PL-03`）处理速率不一，聚合顺序变化容易引起浮点累加漂移。
2. **固定模腔填充与测厚传感器失真**：批量模具不满模时会注入空模占位行，测厚仪夹具打滑时会产生负值或非有限哨兵值，若混入分母或梯度将直接扭曲统计量与模型权重。
3. **非均匀微批与整批训练偏差**：若在微批层面直接做“均值再求均值”或逐微批做梯度裁剪，微批与整批更新结果会出现系统性偏移。
4. **过度蒸煮酥脆批次污染与版本切换串扰**：蒸煮超时导致软木胞壁脆化塌陷的异常分片，以及规则版本回滚后的旧版本在途批次，必须被隔离在生产检查点之外。

## 2. 模块依赖拓扑与门面隔离

系统由 7 个领域子包构成严格有向无环图（DAG），所有跨子包调用仅允许通过目标子包的 `contracts.py`、`service.py` 或 `__init__.py` 暴露的公共契约进行，禁止直接引用其他子包的内部核心算法文件：

```text
bale_store (持久化账本/规则版本/乐观锁检查点)      bark_batcher (压块窗界过滤/分片/空模填充)
       ^             ^                ^                    ^            ^
       |             |                |                    |            |
       +-------------+----------------+----+               |            |
       |             |                |    |               |            |
cell_normalizer (特征防抵消缩放/哨兵隔离) <---------------+------------+
       ^                                   |
       |                                   |
press_fold (规范键排序与树形高精度折叠) <--+
       ^          ^
       |          |
boil_updater (微批原始梯度累积/裁剪/衰减调度)
       ^
       |
rebound_judge (漂移裁决/酥脆分片隔离/迟到撤回/版本保护)
       ^
       |
cork_verify (批前后对账/五态等价对拍/线性基准)
```

各子包依赖清单：
- `bale_store`：无同级子包依赖，仅依赖 Python 标准库 `sqlite3` / `json` / `hashlib`。
- `bark_batcher`：无同级子包依赖。
- `cell_normalizer`：仅依赖 `bark_batcher.contracts` 与 `bale_store.contracts`。
- `press_fold`：仅依赖 `bark_batcher.contracts`、`cell_normalizer.contracts` 与 `cell_normalizer.service`。
- `boil_updater`：仅依赖 `press_fold.contracts`、`press_fold.service`、`bale_store.contracts` 与 `bale_store.service`。
- `rebound_judge`：仅依赖 `press_fold.contracts`、`boil_updater.contracts`、`boil_updater.service`、`bale_store.contracts` 与 `bale_store.service`。
- `cork_verify`：编排调用上述六个子包的 `contracts` 与 `service`。

## 3. 核心数值与状态机设计

### 3.1 特征标准化与数值稳定性
`cell_normalizer.pore_scaler` 对 `pore_density`、`moisture_pct`、`press_mpa`、`cell_wall_um` 与 `steam_min` 五维物理特征执行偏移标准化：
- 先检查 `is_padding` 与 `thickness_raw_mm` 物理边界（有限值且落在 `(0.0, 200.0]`），并校验全部特征值有限；任意异常项均被隔离，赋予 `mask_weight = 0.0` 与零特征向量。
- 对有效特征执行参考锚点偏移 `(x - baseline_mean)`，当尺度标准差低于 `variance_eps` 时启用零方差保护并输出 `0.0`，随后施加对称幅值限幅以防止极端数值溢出。

### 3.2 规范键排序与平衡树高精度折叠
`press_fold.bale_reduce` 在聚合任何批次或跨压机分片前，先剔除 `mask_weight == 0.0` 的填充与哨兵记录，再按规范主键 `bale_code` 升序排列。求和与二阶中心矩采用平衡二叉树两两归约配合高精度十进制上下文（34 位有效数字），且方差计算先减去首项有效基准锚点再累计平方偏差，避免大偏移量相减引发的有效数字抵消。跨压机合并保留完整的有效样本充分统计量或规范序合并，确保逐条、微批、整批、乱序与填充多压机分片五种形态下的聚合结果偏差不高于 `1e-12`。

### 3.3 微批梯度累积与后置裁剪
`boil_updater.elastic_accum` 在微批累积窗口内保存各微批的未归一化原始梯度总和、原始损失总和及有效样本计数，并严格核验每个折叠摘要的 `rule_version` 与当前累加器版本一致。直到窗口冲洗（flush）时才除以累计总有效样本数，随后对全批平均梯度执行单次全局 L2 范数裁剪，并依据当前已提交步数计算水浴衰减学习率，保证微批更新与整批更新完全等价。

### 3.4 SQLite WAL 持久化与版本隔离
`bale_store.bale_wal` 在初始化时启用 `WAL` 日志模式与外键约束（测试环境支持 `:memory:`）。核心表包括：
- `rule_versions`：记录规则版本、标准化基线、漂移阈值及激活/回滚状态。
- `press_checkpoints`：保存压机范围检查点权重、步数、回弹基线与递增 `revision`（乐观锁）。
- `batch_ledger`：以 `batch_id` 为主键，绑定 `digest_hash` 实现幂等提交；同批次同摘要重放返回已有记录，同批次异摘要直接抛出冲突异常。
- `quarantine_events`：记录过度蒸煮酥脆分片隔离与迟到复检撤回事件。

当调用 `rollback_rule_version` 时，账本在单事务中恢复目标规则版本并回退检查点修订；下游 `boil_updater` 与 `rebound_judge` 在接收批次前核对账本当前激活版本，从而拦截任何携带已作废版本号的在途脏批。

## 4. 后续阶段演进预留

当前架构在契约层保留了清晰的第二阶段扩展位（不影响现有主链路行为）：
- **非线性蒸煮耦合特征**：可在 `RuleProfile` 中扩展二次交互项权重与温区映射系数，保持特征向量向后兼容。
- **多产线增量快照压缩**：可在 `bale_store` 增加定期检查点归档表，用于超长周期（季度级）压机历史回溯。
- **异步复检补偿队列**：可在 `rebound_judge` 接入批量迟到复检窗口合并，降低高频单条撤回对检查点修订号的竞争。
