# Offline daily reorder (Linux, Python 3.12+, NumPy)
Run `python3 -B tools/coldboot/daily_reorder.py CONFIG.json OUTPUT_DIR`. The destination parent must exist. No network, DB access, scheduling, activation or fallback to a previous distribution. Use a fresh version name.

## Freeze contract
Paths are relative to CONFIG. Supply `previous`, `previous_version`, `previous_sha256`, `mask`, `mask_sha256`, `map_version`, `base_version`, `public`, `public_sha256`, `daily`, `daily_sha256`, `identity_spec`, `run_id`, `data_cutoff_bjt` (ISO midnight +08:00), `purpose` and `weights`. Evaluation settings only: `{"alpha":0.2,"half_life_days":14,"K":32}`. The trusted freezer must provide the pins, identity and run metadata. `code_sha` identifies the Python generator content.

Both files are JSONL. Every record includes the exact PR-2 identity_spec, row_freq (decimal IDs) and edge_freq (lower:upper). Public records also require base_version. Restore the audited corpus and hash parameters, replay per-document Engram groups, remove hot IDs, deduplicate each group and count rows and all unordered pairs. Never infer observations from a permutation. Missing public data is fatal.

In one read-only repeatable-read snapshot, export JSON objects from the following parameterized query, not the raw CR11 payloads. Freeze all eligible days, not just the latest run. Verify counts against the immutable run ledger; recover frame metadata before use if raw batches were pruned. Do not omit unmatched metadata.
```sql
SELECT t.*, b.frames FROM reorder_training t
LEFT JOIN engram_cooccur_batches b USING(stream_id,batch_seq)
WHERE t.identity_spec = $1::jsonb AND t.day_bjt < $2::date
ORDER BY t.day_bjt,t.stream_id,t.batch_seq;
```
Duplicate batch keys, future shards, empty deltas and invalid rows fail closed. Pack-2-1 uses integer row counts from the supplied increment. Supply only the intended interval. Legacy JSONL weights and edges are validated provenance inputs, not ranking controls.

## Promotion boundary
`format-test` is NEVER eligible for deployment. Require `candidate`, independently authorized provenance and pins, successful frozen replay, domain gates, fresh blind validation, formal ABBA and operator approval. PR-4 must compare previous_version, bind the physical cold table and atomically switch configuration. Neither mode modifies an active release. Full map geometry tests with sparse fixtures do not establish full graph throughput, production benefit or corpus completeness.


## Daily pack-2-1 host
Each CR11 group contributes once per distinct cold row. Move full pages with at least one row occurring twice or more to the front; sort their qualifying rows by descending count then previous slot, then fill with the other selected rows in previous order. Unselected pages move intact. A partial final page stays fixed. There is no independent edge weight.

Install the two user units and a private runtime containing daily_host.py, daily_reorder.py, split.py and cold_layout.py. In the user state directory m23-daily-reorder, set REORDER_ENTRY in host.env and DATABASE_URL in database.env (0600, read-only database role). config.json supplies root, initial_bjt, baseline, baseline_version, baseline_sha256, mask, mask_sha256, stream_masks, identity_spec, evaluation, evaluation_sha256 and keep (default 7). Use a single verified model and mask per feed. The evaluation file contains four domains of four windows each, little-endian uint32 groups with 0xffffffff before each window.

The timer runs at 03:30 Asia/Shanghai. The read-only snapshot starts at the last published cutoff and ends at local midnight. On rejection the old pointer stays intact. All 12 domain metrics must be within 2% of the pinned baseline. --trial uses a separate drill tree and applies the same rejection policy as normal publication. `python3 daily_host.py CONFIG --resolve [VERSION]` returns a pinned `{mask, mask_sha256, cold_layout}` fragment for next-start or rolling consumers. Resolve once per build; never substitute a new map for an already packed physical table. Explicit version takes precedence over latest. Publication is local, not a live rollout.

## Adaptive daily threshold
The host uses one read-only snapshot. Hold back the final fifth (rounded up) by batch arrival, excluding exact held frame payloads from training. Compare planned bytes with the previous layout across all nonempty holdout windows (including tails). Use `min_freq_ladder` in host config (default `[2,3,5]`, strictly increasing integers >=2). Every attempt uses the same training counts. The first threshold with strictly fewer production bytes and all 12 public metrics within +2% of the pinned baseline wins. Failure leaves the previous pointer untouched, including in a drill. The manifest records `min_freq`, split counts and `evaluation` (pages, reads and bytes at 128 KiB gap). These are simulations, not device throughput.

## Fixed-mask generations
Use a fresh state root per generation. Set initial_bjt to the first clean Beijing midnight. Pin the exact mask digest in mask_sha256 and identity_spec.mask. Rebuild the 16 evaluation windows from full logical rows, not the old misses. Pin their digest and the matching baseline.
The trusted operator supplies stream_masks, a mapping from SHA-256 of each canonical PostgreSQL stream UUID string (UTF-8) to this mask digest. Rotate stream IDs when changing masks. Never infer the generation from arrival time. Unknown or late streams reject the entire run, including holdout data. A reused stream ID cannot establish provenance; do not enroll it. Resolve the three fields together and merge into the formal launch configuration; the timer does not activate an engine.
