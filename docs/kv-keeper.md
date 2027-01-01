# DeepSeek 4.1 local KV leases (Linux)

The direct-layout server starts a separate KV Keeper next to the weight socket. `BASALT_KV_DIR` resolves relative to that socket directory (or supply an absolute directory); `BASALT_KV_MIB` bounds allocated payloads. The production profile sets 8192 MiB. Changes take effect when the KV Keeper starts. The directory must be private and support preallocation. No exit flush, restart scan or named conversation archive is used. Losing the Keeper loses the cache, not the ability to serve.

On a single GPU, base text prompts publish the completed prefill boundary. Only compressed rows and running state go to an unlinked file; token history comes from the matching incoming request. On a cold miss in the ordinary tiers, the new engine maps the committed FD directly, verifies its digest and transfers the regions to device memory. This eliminates a host staging copy, not PCIe traffic. The cache is sensitive even without text; isolate the local account. Bump the KV ABI tag when changing region order or numerical semantics.

Run `python -m pytest -s ext/keeper/test_kv.py` on Linux with g++ and 800 MiB free. This tests real FD reuse and crash handling, not CUDA inference.
