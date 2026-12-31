# Manual cold layout rollout (Linux)
1. CR11: check telemetry authorization rotation, correct Hot50 pin and the stream/model/hash binding. Never collect text.
2. Ledger: freeze a repeatable-read export of eligible immutable shards. Check conflicts, missing batches, quarantine and run totals.
3. Train: restore and verify the authorized 266M-token public corpus and its group statistics first. Do not use the format-test artifact. Freeze inputs and parameters, replay twice, compare hashes, verify the full bijection, run blind domain checks and obtain clean G4 and independent formal ABBA acceptance.
4. Release: approve the candidate manifest SHA independently of its directory. Restrict config, history, release and runtime directories to trusted operators. Preserve the previous map, original verified cold generation and all paired arms. Run manually; no timer or service mutation.

```sh
python3 tools/coldboot/rollout_reorder.py publish --release "$RELEASE" --config "$CONFIG" --expected "$OLD_CONFIG_SHA" --version "$OLD_VERSION" --folder "$VERSION_DIR" --approval "$APPROVED_MANIFEST_SHA" --public "$PUBLIC_STATS" --previous-cold "$OLD_COLD"
python3 tools/coldboot/rollout_reorder.py rollback --release "$RELEASE" --config "$CONFIG" --expected "$PUBLISHED_CONFIG_SHA" --version "$PUBLISHED_VERSION"
```

Use rollback only on explicit request. The expected hash is over the exact current config bytes. The previous-cold argument records the retained file path and identity; omit only for fresh builds without a paired file. The private sibling rollback record is keyed by the published config digest. Do not edit it. Only cold_layout changes; running generations are untouched. The path must resolve on the next supervisor host.

## Local pool reuse and interruption recovery
Use a new original-order formal generation with cold_identity in its verified receipt. Provision an independent random 32-byte cold-proof.key in the private configured runtime root (owner only, mode 0600); never put its contents in config, logs or arguments. Protect this trust root and builder from untrusted writes. The HMAC is local authentication, not a transferable signature. A compromised same-user signer is outside the trust model.
Build each external arm using build_reordered.py --release RELEASE --config CONFIG --cold ORIGINAL --target TARGET. The original must be the leased original file. The signed receipt is an inode xattr written before publication; the volume must support user xattrs and hard links. No copying, stripping attributes, code changes or key rotation without rebuilding. Older receipts lacking cold_identity are rejected for reuse. External target verification reads the complete cold file on each reload; budget this separately from fresh cold boot.
After stopping readers and confirming holder health, use only coldboot_formal.py --config CONFIG --reuse-pools --cold-file MATCHED_FILE. On interruption stop readers, explicitly restore the prior config and rerun that entry with the matching old cold file. Require a full directory rewrite, hot-slot verification, unchanged holders, loaded health and a real inference check. Changing config alone does not repair a partially rewritten directory. Never auto-fallback or schedule.
