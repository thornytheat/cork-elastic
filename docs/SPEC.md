# 工程契约与验收规格 (`cork_elastic`)

## 1. 数据契约规格

### 1.1 软木压块原始记录 (`CorkBaleRecord`)
| 字段 | 类型 | 物理含义与约束 |
| :--- | :--- | :--- |
| `bale_code` | `str` | 料块唯一规范编号（如 `CB-2026-0001`），填充槽位为空串 |
| `press_line` | `str` | 压机分片产线编号（如 `PL-01`、`PL-02`、`PL-03`） |
| `steamed_at_s` | `int` | 蒸煮出浴时间戳（秒），需满足 `[window_start_s, window_end_s)` |
| `steam_min` | `float` | 沸水蒸煮时长（分钟） |
| `press_mpa` | `float` | 液压成型保压压力（MPa） |
| `pore_density` | `float` | 软木栓皮皮孔/气孔密度（个/cm²） |
| `moisture_pct` | `float` | 蒸煮后含水率（%） |
| `cell_wall_um` | `float` | 软木细胞壁厚度（µm） |
| `thickness_raw_mm` | `float` | 卸压测厚仪原始读数（mm），非有限值或 `<= 0` 或 `> 200` 判定为失真哨兵 |
| `rebound_pct` | `float` | 24 小时回弹恢复率观测值（%） |
| `rule_version` | `int` | 关联的蒸煮压块校准规则版本号 |
| `is_padding` | `bool` | 是否为空模填充槽位；`True` 时在所有统计与梯度中零贡献 |

### 1.2 折叠摘要 (`PressFoldDigest`)
- `rule_version`: 参与折叠的统一规则版本号。
- `valid_count`: 非填充、非哨兵有效料块数量。
- `padded_count`: 被掩码屏蔽的空模填充槽位数量。
- `sentinel_count`: 被隔离的测厚失真或非有限数值料块数量。
- `rebound_mean`: 有效料块回弹恢复率高精度均值。
- `rebound_variance`: 有效料块总体方差（经锚点平移防抵消计算）。
- `loss_sum` / `loss_mean`: 线性回弹预测均方误差原始总和与均值。
- `grad_sums`: 与特征维度对齐的原始未平均梯度总和元组（6 维：5 特征 + 1 偏置）。
- `canonical_digest`: 基于规范排序有效料块编号与高精度摘要生成的 SHA-256 校验摘要。

## 2. 数值与一致性验收指标

1. **蒸煮窗界精确性**：时间戳等于 `window_start_s` 的料块必须纳入；时间戳小于 `window_start_s` 或等于 `window_end_s` 的料块必须剔除。
2. **空模与哨兵严格零贡献**：向有效批次注入任意数量的 `is_padding=True` 行或 `thickness_raw_mm in (-999.0, 0.0, NaN, Inf)` 失真行，折叠得到的 `valid_count`、`rebound_mean`、`rebound_variance` 与 `grad_sums` 必须与纯净批次完全一致（误差 `<= 1e-12`）。
3. **零方差与大偏移防抵消**：当某特征列为常数（标准差为 `0.0`）时，标准化输出必须为 `0.0` 且不产生 `NaN`/`Inf`；当观测值带有 `1e9` 级大常数偏移时，方差与均值计算不得丢失有效精度。
4. **五态等价要求**：同一批有效软木压块在以下 5 种执行形态下，最终回弹均值、回弹方差、累计平均梯度、更新后权重向量及校验摘要均须一致（最大绝对差 `<= 1e-12`）：
   - 单条逐行提交（`single`）
   - 微批切分累积（`microbatch`）
   - 整批一次提交（`full_batch`）
   - 乱序重排提交（`shuffled`）
   - 多压机分片含空模填充并行折叠再归并（`padded_sharded`）
5. **异常隔离与回滚安全**：
   - 过度蒸煮导致酥脆塌陷的异常分片触发降权隔离并记入 `quarantine_events`，不污染主权重检查点。
   - 迟到压缩复检撤回可从账本标记原批次为 `retracted`，并输出无该批次污染的重算摘要。
   - 规则版本回滚后，任何携带已失效版本号的迟到或重放批次均被拒绝，检查点修订号保持不变。
6. **幂等与并发安全**：
   - 重复提交相同 `batch_id` 与相同 `canonical_digest` 仅返回幂等命中标志，不重复递增步数。
   - 重复提交相同 `batch_id` 但不同 `canonical_digest` 必须拒绝并报错。
   - 使用过期 `revision` 更新检查点必须触发乐观锁冲突异常。
7. **线性扩展性能**：
   - 处理 `1000` 条料块批次的端到端时间随样本量呈近似线性 `O(N)` 增长，峰值内存保持线性可控。

## 3. CLI 与 HTTP 协议规范

### 3.1 命令行子命令
- `python3 -m cork_elastic.cli demo [--db-path <path>]`
- `python3 -m cork_elastic.cli bench --items <N> --batch-size <B>`
- `python3 -m cork_elastic.cli fault-replay`
- `python3 -m cork_elastic.cli serve --host <host> --port <port> [--db-path <path>]`

### 3.2 HTTP 状态码与返回体
- 所有接口均返回 `application/json; charset=utf-8`。
- 参数校验失败返回 `400`；版本冲突、乐观锁冲突或摘要冲突返回 `409`；未命中资源或路径返回 `404`；正常处理返回 `200`。
