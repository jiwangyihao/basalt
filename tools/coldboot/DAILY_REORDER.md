# Offline daily reorder (Linux, Python 3.12+, NumPy)
Run `python3 -B tools/coldboot/daily_reorder.py CONFIG.json OUTPUT_DIR`. The destination parent must exist. No network, DB access, scheduling, activation or fallback to a previous distribution. Use a fresh version name.

## Freeze contract
Paths are relative to CONFIG. Supply `previous`, `previous_version`, `previous_sha256`, `mask`, `map_version`, `base_version`, `public`, `public_sha256`, `daily`, `daily_sha256`, `identity_spec`, `run_id`, `data_cutoff_bjt` (ISO midnight +08:00), `purpose` and `weights`. Evaluation settings only: `{"alpha":0.2,"half_life_days":14,"K":32}`. The trusted freezer must provide the pins, identity and run metadata. `code_sha` identifies the Python generator content.

Both files are JSONL. Every record includes the exact PR-2 identity_spec, row_freq (decimal IDs) and edge_freq (lower:upper). Public records also require base_version. Restore the audited corpus and hash parameters, replay per-document Engram groups, remove hot IDs, deduplicate each group and count rows and all unordered pairs. Never infer observations from a permutation. Missing public data is fatal.

In one read-only repeatable-read snapshot, export JSON objects from the following parameterized query, not the raw CR11 payloads. Freeze all eligible days, not just the latest run. Verify counts against the immutable run ledger; recover frame metadata before use if raw batches were pruned. Do not omit unmatched metadata.
```sql
SELECT t.*, b.frames FROM reorder_training t
LEFT JOIN engram_cooccur_batches b USING(stream_id,batch_seq)
WHERE t.identity_spec = $1::jsonb AND t.day_bjt < $2::date
ORDER BY t.day_bjt,t.stream_id,t.batch_seq;
```
The selected run_id supplies delta counts only. Duplicate keys, future days, zero delta or missing inputs abort. Each raw day is aged once. Row and edge totals normalize separately; absent online edges retain the public edge distribution. SQLite spills reductions to disk. Each placed row contributes its top K outward neighbors; ties use old slot then ID. Unscored rows preserve old relative order.

## Promotion boundary
`format-test` is NEVER eligible for deployment. Require `candidate`, independently authorized provenance and pins, successful frozen replay, domain gates, fresh blind validation, formal ABBA and operator approval. PR-4 must compare previous_version, bind the physical cold table and atomically switch configuration. Neither mode modifies an active release. Full map geometry tests with sparse fixtures do not establish full graph throughput, production benefit or corpus completeness.
