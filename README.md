> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# news_vector_rollup

资讯热榜近实时倒排 + INT8 量化向量双索引增量发布、违规稿件秒级摘除与段合并回滚服务（Python 3.11 纯标准库实现，无第三方依赖，CLI + HTTP JSON API）。

## 核心能力

- **突发新闻稿件增量流接入 (`breaking_stream_intake`)**：中英双语分词、稠密向量校验、幂等去重与版本生效区间 `[effective_from, effective_to)` 冲突拦截（TRAP-25）。
- **增量倒排词项段写入 (`term_posting_writer`)**：BM25 词频/逆文档频率统计与 Welford 单遍方差稳定化权重归一化（TRAP-32），避免大偏移词频下的灾难性抵消。
- **INT8 量化向量分桶 (`quant_vector_bucket`)**：纯标准库实现对称与非对称 INT8 向量量化、粗粒度符号桶划分与余弦检索，带零向量安全下界保护及 `0.0` 零点精确映射（TRAP-36）。
- **合规摘除水位与乐观版本锁 (`takedown_barrier`)**：基于 SQLite WAL 的单调递增合规摘除水位与 `BEGIN IMMEDIATE` 乐观锁校验（TRAP-26），阻断过期写入与过时水位发布。
- **双索引段合并压缩 (`segment_compactor`)**：合并多份增量倒排/向量段并物理清理违规摘除稿件，内置水位与配置哈希感知缓存失效机制（TRAP-54）。
- **异构双路混合检索与安全评测 (`dual_index_search`)**：在合并前即可按实时摘除水位屏蔽违规稿件，采用 RRF + 分通道校准融合 BM25 与 INT8 量化余弦得分（TRAP-50），并提供空相关集安全评测指标（TRAP-43）。
- **代际日志与合规回滚 (`rollup_journal`)**：SQLite WAL 持久化代际指针切换，回滚历史代际时严格校验快照摘要并保留最新合规摘除水位，签发可审计回滚校验单。

## 快速运行

### 1. 运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 运行 CLI 演示与降级验证

```bash
# 正常主链路：增量发布 -> 合规秒级摘除 -> 段合并物理清理 -> 代际回滚与合规防复活验证
PYTHONPATH=src python3 -m news_vector_rollup.cli demo

# 异常与降级场景：生效区间重叠、超大偏移词频、全零向量、过时乐观锁、缓存失效、空相关集评测
PYTHONPATH=src python3 -m news_vector_rollup.cli degraded
```

### 3. 启动 HTTP JSON API 服务

```bash
PYTHONPATH=src python3 -m news_vector_rollup.api --host 0.0.0.0 --port 8000
```

或通过 Docker Compose 启动（默认宿主机端口 `18205`）：

```bash
docker compose up --build -d
curl -s http://127.0.0.1:18205/healthz
curl -s http://127.0.0.1:18205/routes
```

## HTTP API 路由

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 服务健康状态、活跃代际号与当前合规摘除水位 |
| `GET` | `/routes` | 返回所有已注册 JSON 接口清单 |
| `GET` | `/api/journal` | 查看代际日志与当前活跃段列表 |
| `POST` | `/api/ingest` | 增量写入突发新闻微批并生成倒排 + 量化向量分段 |
| `POST` | `/api/takedown` | 记录违规稿件并推进合规摘除水位 |
| `POST` | `/api/compact` | 合并活跃分段、物理清理已摘除稿件并刷新缓存 |
| `POST` | `/api/rollback` | 回滚活跃指针至历史代际并输出签名合规校验单 |
| `POST` | `/api/query` | 执行 BM25 + INT8 余弦融合检索与可选评测计算 |

## 文档索引

- [契约与存储规范](docs/SPEC.md)
- [功能模块与工程深度登记](docs/DEPTH.md)
- [默认运行策略配置](configs/rollup_policy.json)
