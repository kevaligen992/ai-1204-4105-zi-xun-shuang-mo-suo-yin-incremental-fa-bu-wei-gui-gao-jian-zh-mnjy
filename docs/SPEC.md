# 契约与存储规范 (SPEC)

## 1. 业务对象与交付产物

- **核心业务输入对象**：突发新闻稿件增量流（含中英文本、`version`、生效区间 `[effective_from, effective_to)`、稠密向量 `embedding` 与可选词项偏置 `term_boosts`）及合规摘除指令流。
- **核心业务交付产物**：受合规摘除水位约束的活跃双索引检索段（倒排词项段 + INT8 量化向量段快照）以及可审计的代际回滚合规校验单（`ComplianceRollbackReceipt`）。

## 2. 模块边界与无环依赖 (DAG)

系统划分为 7 个物理独立子包（均位于 `src/news_vector_rollup/` 下）和 1 个轻量存储内核 `core/segment_db.py`，跨模块仅允许经 `__init__`、`contracts` 或 `service` 公开契约层调用，禁止跨子包访问私有算法文件。

```text
core/segment_db
  ├── breaking_stream_intake
  │     ├── term_posting_writer
  │     └── quant_vector_bucket
  ├── takedown_barrier
  ├── segment_compactor  <-- (term_posting_writer, quant_vector_bucket, takedown_barrier)
  ├── dual_index_search  <-- (term_posting_writer, quant_vector_bucket, takedown_barrier)
  └── rollup_journal     <-- (takedown_barrier, segment_compactor)
```

## 3. SQLite WAL 表结构

| 表名 | 关键字段 | 职责 |
| --- | --- | --- |
| `control_state` | `singleton_id=1`, `takedown_watermark`, `lock_version`, `active_generation` | 单例控制态，承载合规摘除水位、乐观锁版本与当前活跃代际指针 |
| `article_intervals` | `(article_id, version)`, `effective_from`, `effective_to`, `content_hash` | 持久化稿件版本生效区间，支撑跨批次重叠区间冲突检测 |
| `takedown_events` | `watermark (AUTOINCREMENT)`, `article_id`, `reason`, `operator_id`, `severity` | 合规摘除流水，每次写入单调推进水位与锁版本 |
| `segments` | `segment_id`, `kind`, `status`, `generation_id`, `takedown_watermark`, `snapshot_path`, `checksum` | 注册增量段（`delta`）与合并段（`compacted`）及其原子快照 SHA-256 摘要 |
| `generations` | `generation_id`, `parent_generation_id`, `action`, `active_segment_ids_json`, `takedown_watermark`, `lock_version` | 不可变代际变更日志，支撑按代际精确回滚与审计追踪 |

## 4. 原子快照与状态传播规则

1. **原子落盘**：所有分段快照均先写入同目录临时文件并 `fsync`，再通过 `os.replace` 原子替换目标文件，读取时强制核验 SHA-256 校验和。
2. **秒级摘除传播**：
   - 写入 `takedown_events` 后，`dual_index_search` 在段合并尚未触发前即按实时水位过滤违规稿件；
   - `segment_compactor` 在执行段合并时物理剔除违规稿件并重算倒排 DF/IDF 与量化桶，同时清空旧水位对应的合并缓存；
   - `rollup_journal` 回滚到历史代际时，绝不回退 `takedown_watermark`，并生成签名校验单列出受实时水位屏蔽的违规稿件列表（或通过 `sanitize_with_compaction=True` 生成物理清理后的回滚段）。

## 5. HTTP JSON API 契约

- 统一返回 `Content-Type: application/json; charset=utf-8`。
- 业务错误返回结构化错误体 `{"error_code": "...", "message": "...", "details": {...}}`：
  - `400 VALIDATION_ERROR`：字段缺失、维度不匹配或非法 JSON。
  - `404 SEGMENT_NOT_FOUND` / `NOT_FOUND`：分段、代际或路由不存在。
  - `409 INTERVAL_CONFLICT`：同稿件生效时间区间重叠或版本倒挂（TRAP-25）。
  - `409 STALE_VERSION_CONFLICT`：乐观锁版本或摘除水位过期（TRAP-26）。
  - `422 ROLLBACK_VIOLATION`：目标回滚代际不包含有效活跃段。
