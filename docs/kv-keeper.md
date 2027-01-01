# DeepSeek 4.1 local KV leases (Linux)

The formal cold and reuse launchers resolve `BASALT_KV_DIR` under the deployment state root (`kv-cache` by default), separately from `keeper/s`. An absolute disk path is also accepted. The production profile caps payloads at 8192 MiB (`BASALT_KV_MIB`). The private directory must support preallocation. On tmpfs or ramfs the server skips the KV Keeper and continues normally. No exit flush, restart scan or named conversation archive is used. Losing the Keeper loses the cache, not the ability to serve.

On a single GPU, base text prompts publish at 65,536-token intervals from the resumed position and at the completed prefill boundary. Cancellation publishes only a fully computed chunk at least 32,768 tokens beyond the last commit. The lease socket allows 10 seconds for disk allocation. Only compressed rows and running state go to an unlinked file; token history comes from the matching incoming request. On a cold miss in the ordinary tiers, the new engine maps the committed FD directly, verifies its digest and transfers the regions to device memory. This eliminates a host staging copy, not PCIe traffic. The cache is sensitive even without text; isolate the local account. Bump the KV ABI tag when changing region order or numerical semantics.

Run `python -m pytest -s ext/keeper/test_kv.py` on Linux with g++ and 800 MiB free. This tests real FD reuse and crash handling, not CUDA inference.

## Cross-instance exchange

Use the existing encrypted tunnel to the loopback listener. Set `BASALT_KV_BEARER_TOKEN_FILE` to a private file containing a shared ASCII token. The server removes the path before spawning any engine and passes it to the KV Keeper only. Without credentials, local leases still work. Set `BASALT_KV_PORT` (18781), `BASALT_KV_PEER_URLS` (space-separated old Keeper then host), `BASALT_KV_MIRROR_URL` (host) and `BASALT_KV_RATE_MIB` (256 MiB/s per stream) before the Keeper starts. Use HTTPS or loopback tunnel URLs; no redirects.

Host: `python ext/keeper/kv_keeper.py --mirror-dir "$CACHE" --quota-mib 8192 --port 18781 --bearer-token-file "$TOKEN_FILE"`. Use a dedicated private disk directory. The host accepts PUT and restores its LRU from committed files; card endpoints are read-only. Both serve authenticated `GET /kv/index?model_fingerprint=...` and `GET /kv/<model_fingerprint>/<prefix_hash>/<length>`. No prompt text or ID sequence is sent.

Model preparation sends a nonblocking local hint. A bounded worker prefetches four hot prefixes, then handles demand misses and mirrors local commits. A miss never waits for a download: the current request can cold-fill, and later requests can reuse verified pages. The model key includes the verified direct-layout body rather than the generation-specific map header. Test with `python -m pytest -s ext/keeper/test_cross.py` on Linux with at least 2 GiB of scratch disk.
