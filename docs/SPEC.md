# 契约与存储规范 (SPEC)

## 1. 业务对象与交付产物

- **核心业务输入对象**：突发新闻稿件增量流（含中英文本、`version`、生效区间 `[effective_from, effective_to)`、稠密向量 `embedding` 与可选词项偏置 `term_boosts`）及合规摘除指令流。
- **核心业务交付产物**：受合规摘除水位约束的活跃双索引检索段（倒排词项段 + INT8 量化向量段快照）以及可审计的代际回滚合规校验单（`ComplianceRollbackReceipt`）。

## 2. 模块边界与无环依赖 (DAG)

系统划分为 8 个物理独立子包（均位于 `src/news_vector_rollup/` 下）和 1 个轻量存储内核 `core/segment_db.py`，跨模块仅允许经 `__init__`、`contracts` 或 `service` 公开契约层调用，禁止跨子包访问私有算法文件。

```text
core/segment_db
  ├── batch_publish          <-- (intake, term_posting_writer, quant_vector_bucket,
  │                             takedown_barrier, rollup_journal, segment_compactor.config)
  ├── breaking_stream_intake
  │     ├── term_posting_writer
  │     └── quant_vector_bucket
  ├── takedown_barrier
  ├── segment_compactor  <-- (term_posting_writer, quant_vector_bucket, takedown_barrier)
  ├── dual_index_search  <-- (term_posting_writer, quant_vector_bucket, takedown_barrier)
  └── rollup_journal     <-- (takedown_barrier, segment_compactor)
```

`batch_publish` 是发布入口编排层（M8）：不实现分词/量化/检索算法，只组合既有服务并新增批次账本、回执存储与恢复裁定。

## 3. SQLite WAL 表结构

| 表名 | 关键字段 | 职责 |
| --- | --- | --- |
| `control_state` | `singleton_id=1`, `takedown_watermark`, `lock_version`, `active_generation` | 单例控制态，承载合规摘除水位、乐观锁版本与当前活跃代际指针 |
| `article_intervals` | `(article_id, version)`, `effective_from`, `effective_to`, `content_hash`, `recorded_at` | 持久化稿件版本生效区间，支撑跨批次重叠区间冲突检测 |
| `takedown_events` | `watermark (AUTOINCREMENT)`, `article_id`, `reason`, `operator_id`, `severity` | 合规摘除流水，每次写入单调推进水位与锁版本 |
| `segments` | `segment_id`, `kind`, `status`, `generation_id`, `takedown_watermark`, `snapshot_path`, `checksum` | 注册增量段（`delta`）与合并段（`compacted`）及其原子快照 SHA-256 摘要 |
| `generations` | `generation_id`, `parent_generation_id`, `action`, `active_segment_ids_json`, `takedown_watermark`, `lock_version` | 不可变代际变更日志，支撑按代际精确回滚与审计追踪 |
| `publish_batches` | `batch_id PK`, `request_hash`, `records_json`, `status`, `outcome`, `segment_id`, `generation_id`, `receipt_path`, `receipt_json`, `receipt_digest`, `registered_watermark`, `fence_watermark`, `attempt_count`, 计数字段, `last_error_*` | M8 批次发布意图与状态机（registered/building/committing/published/failed/aborted），幂等键与回执双路持久化 |
| `publish_batch_items` | `(batch_id, item_index) PK`, `article_id`, `version`, `content_hash`, `status`, `decision`, `article_json`, `interval_reserved`, `fence_watermark`, `change_watermark`, `change_detail_json` | M8 逐稿登记/裁定账本，保存归一化稿件以便重试重建同一确定性段 |

M8 批次段 ID 由 `batch_id` 确定性派生：`seg_batch_<safe(batch_id)>`；回执文件为 `<receipt_dir>/<safe(batch_id)>.receipt.json`，与 `publish_batches.receipt_json` 互为副本，回执摘要为除 `receipt_digest` 外规范化 JSON 的 SHA-256 前 24 位。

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
  - `409 BATCH_ID_CONFLICT`：同一 `batch_id` 复用但请求载荷哈希不一致。
  - `409 BATCH_STATE_CONFLICT`：对已发布批次执行登记回滚等非法状态迁移。
  - `404 RECEIPT_NOT_FOUND`：批次回执不存在。
  - `422 ROLLBACK_VIOLATION`：目标回滚代际不包含有效活跃段。
  - `500 BATCH_PUBLISH_FAILED`：批次构建/提交失败且失败状态已持久化，可重试或 `recover`。

## 6. M8 批次发布入口与恢复裁定契约

### 6.1 幂等发布状态机

1. **首次提交** `POST /api/publish/batches`（或 `BatchPublishService.publish(batch_id, records)`）：
   先以只读 `BreakingStreamIntakeService.prepare_records` 完成校验与 TRAP-25 区间裁定；随后在一个 `BEGIN IMMEDIATE` 事务内写入 `publish_batches`、`publish_batch_items`（含归一化稿件 JSON）与本批拥有的 `article_intervals` 行（时间戳钉在 `batch.created_at`）。
2. **确定性构建**：段 ID 恒为 `seg_batch_<safe(batch_id)>`，倒排与量化向量由同一批最终裁定稿件构建为一个 `DualIndexSegmentPayload`；重试只原子替换同一快照与 `segments` 行，绝不新增段。
3. **水位栅栏提交**：提交前重读 `BarrierSnapshot`，以当前水位作为 `expected_watermark` 调用 `RollupJournalService.commit_delta_segment`；若摘除事件在栅栏读取与 CAS 之间落地，CAS 抛 `STALE_VERSION_CONFLICT`，编排层重新裁定、重建同一区段并重试（至多 4 轮）。每批至多一条 `generations` 记录，其 `summary.batch_id` 等于批次 ID。
4. **回执与回读**：提交成功后执行双索引逐项回读（每个 `published` 稿件必须以相同版本同时出现在 `inverted.doc_versions` 与 `vectors.records`；被排除稿件不得残留），组装带摘要的 `PublishReceipt`，原子写 JSON 文件并把回执副本与终态写回 `publish_batches`。
5. **同批重试/回放**：已 `published` 且含回执的批次重复提交直接返回已存回执（不增 attempt、不增代际）；`failed/registering/building/committing` 批次以存储的原始记录与逐稿 JSON 续跑，补齐未完成项。
6. **崩溃采纳**：若发现带 `summary.batch_id` 的代际已存在但批次未终态（提交后、回执前崩溃），直接采纳该代际并补签回执；快照丢失/校验失败时以逐稿 JSON 在同一段 ID 上原地修复快照，不追加代际。
7. **恢复入口** `POST /api/publish/recover` / `BatchPublishService.recover()` 扫描全部非终态批次逐批续跑，返回 `RecoveryReport`。

### 6.2 失败窗口变化裁定

对每个未终态稿件，按以下优先级裁定（结果写入 item 与回执 `adjudication`）：

- `excluded_takedown` / `filter_latest_takedown`：稿件当前处于实时摘除集合（含失败窗口内迟到事件）——不进入新段；若代际已提交后才收到摘除，则回执记 `withdrawn_takedown`，由实时屏障在检索路径屏蔽并由 `segment_compactor` 物理清理。
- `superseded` / `superseded_by_newer_version`：`article_intervals` 中存在 `version` 更高且 `recorded_at > batch.created_at` 的行（即失败期间由其他批次/入口登记的新版本）——本批旧版本不得重新入索引；新版本由其所属批次负责上线。
- `accept_publish`：通过最新水位与版本核查。

### 6.3 登记回滚的区间属主安全

`POST /api/publish/abort`（或 `abort_batch`）仅允许非终态批次：逐稿释放其 `interval_reserved` 区间时，`DELETE FROM article_intervals` 带 `(article_id, version, content_hash)` 精确条件，且先统计其他 `status != 'released'` 的 `publish_batch_items` 属主引用；仍被其他批次占用的区间保留。未被任何代际引用的本批段置 `status='withdrawn'`（快照保留审计）。回滚同样签发 `status="aborted"` 的可读回执。
