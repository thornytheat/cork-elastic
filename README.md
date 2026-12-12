> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 天然软木栓皮蒸煮压块回弹恢复率微批分片聚合与重排等价系统 (`cork_elastic`)

面向天然软木栓皮（*Quercus suber*）蒸煮软化、多压机保压成型与24小时卸压回弹恢复率（`rebound_pct`）训练及批聚合场景的纯 Python 3.11 标准库数值对齐工程。系统针对多压机并行分片、空模填充槽位、测厚仪失真读数、非均匀尾批微批梯度累积以及蒸煮规则版本切换等工业生产环节，提供严格可复现的确定性折叠与状态隔离能力。

## 本地运行与测试验证

本项目仅依赖 Python 3.11 标准库（无第三方包依赖），可直接在本地终端运行全量单元测试与命令行验证工具：

```bash
# 运行标准库全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 若本地已安装 pytest，也可运行
pytest -q

# 运行端到端软木压块回弹聚合演示（输出漂移、版本、隔离与对账摘要 JSON）
PYTHONPATH=src python3 -m cork_elastic.cli demo

# 运行线性吞吐与内存基准测试
PYTHONPATH=src python3 -m cork_elastic.cli bench --items 1000 --batch-size 32

# 运行五态等价与规则版本回滚脏批隔离重放
PYTHONPATH=src python3 -m cork_elastic.cli fault-replay

# 启动本地标准库 HTTP API 服务
PYTHONPATH=src python3 -m cork_elastic.cli serve --host 127.0.0.1 --port 18614
```

## 系统架构与子包职责

`src/cork_elastic/` 划分为七个职责独立的领域子包，遵循严格单向依赖与门面隔离原则（跨子包仅引用 `contracts` 与 `service`）：

| 子包 | 职责说明 | 核心模块 |
| :--- | :--- | :--- |
| `bark_batcher` | 栓皮压块多压机分片切批、半开蒸煮时段窗界过滤与空模填充掩码构造 | `mold_slicer.py`, `service.py` |
| `cell_normalizer` | 气孔率/含水率/保压压力/胞壁厚度防抵消标准化、零方差保护、测厚失真哨兵隔离与填充零贡献 | `pore_scaler.py`, `service.py` |
| `press_fold` | 规范料块编号键排序与两两树形高精度补偿折叠，保证逐条/微批/合批/乱序/多压机填充五态等价 | `bale_reduce.py`, `service.py` |
| `boil_updater` | 微批原始梯度累加、冲洗期全局范数裁剪、水浴步数衰减学习率调度与版本对齐检查 | `elastic_accum.py`, `service.py` |
| `rebound_judge` | 批间回弹率漂移裁决、过度蒸煮酥脆分片降权隔离、迟到压缩复检撤回与版本回滚保护 | `brittle_gate.py`, `service.py` |
| `bale_store` | SQLite WAL 蒸煮规则版本账本、压机检查点乐观锁更新、幂等批提交与原子版本回滚 | `bale_wal.py`, `service.py` |
| `cork_verify` | 批前后对账摘要、五态等价对拍验证器、版本切换脏批重放与线性扩展基准 | `service.py`, `contracts.py` |

## HTTP API 接口说明

本地启动服务后默认监听 `18614` 端口，提供健康检查、路由清单与四类软木压块业务接口：

- `GET /healthz`：返回服务状态、SQLite WAL 连通性与当前激活规则版本。
- `GET /routes`：返回全部已注册接口路径与方法说明。
- `POST /api/bales/batches`：提交软木蒸煮压块批次，完成窗界筛选、特征标准化、确定性折叠、漂移裁决、微批参数更新与幂等落账。
- `GET /api/bales/checkpoints`：查询指定压机范围的最新检查点修订号、权重向量、基线回弹率与规则版本。
- `POST /api/bales/versions/rollback`：原子回滚激活规则版本并恢复对应检查点，隔离旧版本在途脏批。
- `POST /api/bales/reconcile`：对输入软木料块集合执行五态等价对拍与批前后对账校验。

## 数值一致性与演进规划

系统在全链路中落实以下工程约束：
- **半开蒸煮窗界**：严格执行 `[window_start_s, window_end_s)`，杜绝边界压块重复计入或遗漏。
- **填充与哨兵零贡献**：空模填充槽位（`is_padding=True`）及测厚仪失真读数（非有限值或超物理区间）在均值、方差、损失与梯度中的有效权重严格为 `0.0`。
- **五态确定性折叠**：无论数据以单条、微批、整批、乱序或跨压机填充切片进入，经规范 `bale_code` 排序与树形高精度折叠后的统计量与更新权重偏差均控制在 `1e-12` 以内。
- **持久化幂等与乐观锁**：SQLite WAL 账本通过批次主键摘要校验防止重复计账，通过检查点 `revision` 比较交换防止并发覆写。

详细架构约束与后续阶段演进规划（如多水浴温区非线性交互特征与增量分片快照压缩）请参阅 `docs/DESIGN.md` 与 `docs/SPEC.md`。

## 容器化部署（可选）

若需在隔离容器环境中运行 HTTP 服务，可使用仓库根目录配置一键启停：

```bash
# 构建并后台启动服务
docker compose up -d --build

# 停止并清理容器与网络资源
docker compose down --remove-orphans
```
