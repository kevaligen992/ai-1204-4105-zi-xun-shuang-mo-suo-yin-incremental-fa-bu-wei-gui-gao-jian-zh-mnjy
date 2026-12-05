# 工程深度与模块登记 (DEPTH)

- 项目：`news_vector_rollup`（资讯热榜近实时倒排+量化向量双索引增量发布、违规稿件秒级摘除与段合并回滚服务）
- 领域：AI/ML - 搜索与推荐
- 形态：纯后端（Python 3.11 标准库 CLI + HTTP JSON API，无前端页面）
- 状态层：SQLite WAL 元数据与代际日志 + 原子 JSON 双索引段快照 + 批次发布回执（JSON 文件与 SQLite 双副本）

## 功能模块

| 编号 | 模块名 | 职责边界 | 核心源码 | 独立测试 |
| --- | --- | --- | --- | --- |
| M1 | `breaking_stream_intake` | 突发新闻流解析、中英分词、向量校验、幂等去重与生效区间冲突拦截；新增只读 `prepare_records` 供批次网关重试复用归一化稿件 | `src/news_vector_rollup/breaking_stream_intake/contracts.py`, `src/news_vector_rollup/breaking_stream_intake/interval_dedup.py`, `src/news_vector_rollup/breaking_stream_intake/service.py` | `tests/test_breaking_stream_intake.py` |
| M2 | `term_posting_writer` | 增量倒排词项表构建、BM25 IDF 统计与 Welford 方差稳定化权重归一化 | `src/news_vector_rollup/term_posting_writer/contracts.py`, `src/news_vector_rollup/term_posting_writer/welford_posting.py`, `src/news_vector_rollup/term_posting_writer/service.py` | `tests/test_term_posting_writer.py` |
| M3 | `quant_vector_bucket` | 纯标准库 INT8 对称/非对称向量量化、符号分桶与安全余弦相似度计算 | `src/news_vector_rollup/quant_vector_bucket/contracts.py`, `src/news_vector_rollup/quant_vector_bucket/int8_quantizer.py`, `src/news_vector_rollup/quant_vector_bucket/service.py` | `tests/test_quant_vector_bucket.py` |
| M4 | `takedown_barrier` | SQLite WAL 合规摘除水位持久化、违规屏蔽判定与乐观锁 CAS 校验 | `src/news_vector_rollup/takedown_barrier/contracts.py`, `src/news_vector_rollup/takedown_barrier/barrier_lock.py`, `src/news_vector_rollup/takedown_barrier/service.py` | `tests/test_takedown_barrier.py` |
| M5 | `segment_compactor` | 多增量段合并压缩、违规稿件物理清理及水位/配置感知缓存失效控制 | `src/news_vector_rollup/segment_compactor/contracts.py`, `src/news_vector_rollup/segment_compactor/rollup_merger.py`, `src/news_vector_rollup/segment_compactor/service.py` | `tests/test_segment_compactor.py` |
| M6 | `dual_index_search` | 合规水位实时过滤、BM25 与量化向量异构校准/RRF 融合及空相关集安全评测 | `src/news_vector_rollup/dual_index_search/contracts.py`, `src/news_vector_rollup/dual_index_search/hybrid_ranker.py`, `src/news_vector_rollup/dual_index_search/service.py` | `tests/test_dual_index_search.py` |
| M7 | `rollup_journal` | SQLite WAL 代际变更账本、快照校验和核验、回滚指针切换与合规校验单签发 | `src/news_vector_rollup/rollup_journal/contracts.py`, `src/news_vector_rollup/rollup_journal/generation_ledger.py`, `src/news_vector_rollup/rollup_journal/service.py` | `tests/test_rollup_journal.py` |
| M8 | `batch_publish`（别名入口 `publish_entry`，运行时挂 `RollupRuntime.batch_publish`/`batch_publisher`/`publish_gateway`/`batch_coordinator`） | 突发新闻批次发布入口：`batch_id` 幂等登记、确定性双索引段构建、水位栅栏提交、签名可回读回执、失败恢复/重试补齐、迟到摘除过滤撤回、失败窗口新版本/摘除裁定、区间属主安全回滚 | `src/news_vector_rollup/batch_publish/contracts.py`, `src/news_vector_rollup/batch_publish/registry.py`, `src/news_vector_rollup/batch_publish/receipt_store.py`, `src/news_vector_rollup/batch_publish/service.py`, `src/news_vector_rollup/publish_entry.py` | `tests/test_batch_publish.py`（含 `cli.run_batch_recovery_scenario` 28 项断言） |

## 深度登记表

| 编号 | 风险类别 | 触发场景与防护措施 | 处理位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| TRAP-25 | 版本生效区间重叠冲突 | 同稿件不同版本生效区间 `[effective_from, effective_to)` 发生重叠或同版本内容篡改时，拒绝静默覆盖并输出冲突诊断记录或抛出 HTTP 409 | `src/news_vector_rollup/breaking_stream_intake/interval_dedup.py:104` | `tests/test_breaking_stream_intake.py::TestBreakingStreamIntake::test_trap25_overlapping_effective_interval_rejected` |
| TRAP-26 | 过时版本与摘除水位并发覆盖 | 基于 SQLite `BEGIN IMMEDIATE` 对 `lock_version` 与 `takedown_watermark` 执行 CAS 校验，拒绝携带旧锁或旧水位的并发发布与压缩提交 | `src/news_vector_rollup/takedown_barrier/barrier_lock.py:100` | `tests/test_takedown_barrier.py::TestTakedownBarrier::test_trap26_stale_lock_version_rejected_with_conflict` |
| TRAP-32 | 大偏移方差灾难性抵消与零方差除零 | 使用 Welford 单遍递推及 Chan 并行合并公式计算词项与文档长度方差，在 `1e9 + delta` 偏移与零方差常数序列下均保持数值稳定 | `src/news_vector_rollup/term_posting_writer/welford_posting.py:19` | `tests/test_term_posting_writer.py::TestTermPostingWriter::test_trap32_welford_variance_stable_under_huge_constant_offset` |
| TRAP-36 | INT8 量化零向量除零与零点漂移 | 对全零/常量向量启用 `scale_floor` 保护并安全输出零余弦；非对称量化强制区间覆盖 `0.0` 并取整零点，确保 `0.0` 无漂移还原 | `src/news_vector_rollup/quant_vector_bucket/int8_quantizer.py:47` | `tests/test_quant_vector_bucket.py::TestQuantVectorBucket::test_trap36_asymmetric_preserves_exact_zero_point_mapping` |
| TRAP-43 | 空相关集评测除零与伪造指标 | 当标注相关稿件集合为空时，不触发 `ZeroDivisionError` 亦不伪造 `1.0` 或 `NaN`，显式置 `empty_relevant_guard=True` 并返回 `None` 指标与状态码 | `src/news_vector_rollup/dual_index_search/hybrid_ranker.py:198` | `tests/test_dual_index_search.py::TestDualIndexSearch::test_trap43_empty_relevant_evaluation_returns_safe_guard_without_zero_division` |
| TRAP-50 | 异构得分量纲失配与单通道淹没 | 对无界 BM25 与有界 `[-1, 1]` 量化余弦分别独立排序并做 `[0, 1]` 校准后再与 RRF 融合，防止极端高频词项淹没语义向量通道 | `src/news_vector_rollup/dual_index_search/hybrid_ranker.py:68` | `tests/test_dual_index_search.py::TestDualIndexSearch::test_trap50_heterogeneous_bm25_and_vector_fusion_prevents_scale_domination` |
| TRAP-54 | 水位推进或配置变更后合并缓存脏读 | 合并缓存键绑定 `(source_segment_ids, takedown_watermark, config_hash)`，一旦摘除水位上升或量化/BM25 策略切换立即淘汰旧缓存并重新合并 | `src/news_vector_rollup/segment_compactor/rollup_merger.py:18` | `tests/test_segment_compactor.py::TestSegmentCompactor::test_trap54_takedown_watermark_advance_invalidates_stale_compacted_cache` |
| TRAP-58 | 批次构建/提交失败后“已登记却查不到”与重试重复新增段/代际 | `batch_id` 派生确定性段 ID；批次/逐稿状态与归一化稿件持久化；提交后崩溃按 `summary.batch_id` 采纳既有代际并补签回执，快照损坏则同 ID 原地修复；重试走同一 `segments` 行 UPSERT 与至多一条批次代际；回执强制双索引版本级回读 | `src/news_vector_rollup/batch_publish/service.py:230`（`_publish_with_fence`/`_adopt_committed`/`_verify_readback`） | `tests/test_batch_publish.py::CommitCrashRecoveryTestCase`、`tests/test_batch_publish.py::RetryIdempotencyTestCase`、`tests/test_batch_publish.py::CliScenarioTestCase::test_batch_recovery_scenario_all_guarantee_flags_pass` |
| TRAP-59 | 发布期间迟到摘除事件随批次上线 | 提交前重读最新水位并以 `expected_watermark` CAS；摘除与提交竞速触发 `STALE_VERSION_CONFLICT` 后整轮重裁、过滤并重建同一确定性段；提交前已 blocked 的稿件直接排除，回执逐项记录 `excluded_takedown` 与水位 | `src/news_vector_rollup/batch_publish/service.py:470`（`_adjudicate` 与 fence 重试循环） | `tests/test_batch_publish.py::LateTakedownFenceTestCase`、`cli.run_batch_recovery_scenario` 中 `late_takedown_*` 断言 |
| TRAP-60 | 失败窗口内同稿新版本/摘除引发错误回滚或过期版本复活 | 恢复时按 `takedown_events` 与 `article_intervals.recorded_at > batch.created_at` 裁定 `superseded`/`excluded_takedown`，旧版本不再入段；区间回滚带精确 `content_hash` 条件并做跨批次属主引用计数，其他批次仍占有的区间保留 | `src/news_vector_rollup/batch_publish/registry.py:196`（`release_interval_reservation`）、`src/news_vector_rollup/batch_publish/service.py:497` | `tests/test_batch_publish.py::FailureWindowAdjudicationTestCase`（窗口裁定 + 属主安全回滚） |
