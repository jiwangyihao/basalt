# SPDX-License-Identifier: MPL-2.0
"""Fixed direct1 layout and standard-library HTTP/1.1 Range transport."""
from __future__ import annotations

import concurrent.futures
from copy import deepcopy
import hashlib
import mmap
from collections import deque
from functools import partial
from http_ranges import fetch_range, stats
import json
import lzma
import os
import pathlib
import re
import socket
import struct
import threading
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

MAX = 64 << 20
HEADER_BYTES = 65536
ALIGN = 2097152
PLAN_SHA = "0a9dbbd91527e07cd0bc572384e5e3d3ae6ac89f446f5c05ca3d7b4555932658"
EXPERTS_SHA = "d578ebcad64a4ceb27d4d3215e7e6a039e5ad808a22af5d641b1a19953bcfb43"
HEADER_SHA = "cba52290a73f7a332753537af199025d50b5e2113f3c63dc48ead1a82cdf587b"
SIZES = {225: 334067602651, 275: 368041465051, 325: 402015327451}
TIER_FILES = {
    225: "DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt",
    275: "DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt",
    325: "DeepSeek-V4.1-Flash-1214-STQ-3.250bpw.basalt",
}
TABLE = pathlib.Path(__file__).resolve().parents[2] / "data/experts.tsv"
TABLE_PIN = "73fbc337430e31b78f8c16ecf8495d967557bf4890f6d183c8fd735a4e18fae9"
BASE_PIN = "585778780ecf07aa14f51c26951d7e7baaec07f7c9dc7e13e8067308667e0606"
GPU, CPU, EXTRA = 64418792448, 132491553792, 12298151424
ABI = "direct1-" + TABLE_PIN
LOGICAL = "/model/trunk.basalt"
KMETA_WHITELIST = {
    "meta",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json",
    "tokenizer/chat_template.jinja",
    "tokenizer/token_type.json",
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Route:
    def __init__(self, manifest, layout, sections, pin):
        self.pin, self.layout = pin, layout
        self.summary = s = manifest["summary"]
        self.geom = manifest["geometry"]
        self.sections = sections
        self.shared = {"header": 0}
        self.map = [(0, HEADER_BYTES, "shared", 0)]
        self.starts = []
        self.spans = []
        ends = {"gpu": 0, "cpu": 0}
        shared = cursor = HEADER_BYTES
        gap = 0
        for name, (start, size) in self.geom.items():
            check(name not in ("header", "engram") and 0 < size and 0 <= start-cursor < ALIGN, "section")
            if start > cursor:
                self.map.append((cursor, start-cursor, "shared", None))
                gap = max(gap, start-cursor)
            cursor = start + size
            if name != "experts":
                self.shared[name] = shared
                self.map.append((start, size, "shared", shared))
                shared += size
                continue
            pos = start
            for _, _, _, _, n, pool, target in manifest["records"]:
                check(n > 0 and target == ends[pool] and (pool != "gpu" or not target % 16), "pool gap/alignment")
                self.starts.append(pos)
                span = (pos, n, pool, target)
                self.map.append(span)
                self.spans.append(span)
                ends[pool] += n
                pos += n
            check(pos == cursor and all(ends[k] == s[k] for k in ends), "pool totals")
        check(cursor == s["trunk"] and self.starts and len(layout) == self.geom["experts.layout"][1], "trunk")
        self.zero = shared, gap
        self.pools = dict(ends, shared=shared+gap)

    def args(self):
        kinds = dict(cpu="host", gpu="gpu", shared="file")
        return [f"{k}:{kinds[k]}:{v}" for k, v in self.pools.items()]

    def validate_pools(self, lengths):
        check(lengths == self.pools, "actual pool lengths disagree")
        ends = dict.fromkeys(self.pools, 0)
        logical = largest_gap = 0
        for off, n, pool, dest in self.map:
            check(off == logical and n > 0 and pool in ends, "logical coverage")
            logical += n
            if dest is None:
                check(pool == "shared" and n <= self.zero[1], "invalid zero reuse")
                largest_gap = max(largest_gap, n)
                continue
            check(dest == ends[pool], "pool overlap or hole")
            ends[pool] += n
        check((ends["shared"], largest_gap) == self.zero, "zero suffix coverage")
        ends["shared"] += largest_gap
        check(ends == lengths and logical == self.summary["trunk"], "incomplete coverage")

    def mapping(self, abi, gen, path):
        check(abi == ABI, "invalid Keeper ABI")
        self.validate_pools(self.pools)
        check(re.fullmatch(r"[!-~]+", path), "bad logical path")
        lines = [f"{abi} {gen}"]
        for off, n, pool, dest in self.map:
            lines.append(f"{path} {off} {n} {pool} {self.zero[0] if dest is None else dest}")
        return "\n".join(lines) + "\n"


class PayloadHash:
    """Count input to the content digests, separately from control-file authentication."""
    def __init__(self):
        self.bytes = 0

    def update(self, digest, data):
        digest.update(data)
        self.bytes += memoryview(data).nbytes

    def digest(self, data):
        digest = hashlib.sha256()
        self.update(digest, data)
        return digest.hexdigest()


class Keeper:
    def __init__(self, sock, abi, gen):
        check(abi == ABI, "invalid Keeper ABI")
        check(all(re.fullmatch(r"[A-Za-z0-9_.-]+", v) for v in (abi, gen)), "identity")
        self.sock, self.identity = str(sock), f"{abi} {gen}"

        self.local = threading.local()
        self.connections = []
        self.views = {}
        self.lock = threading.Lock()

    def close(self):
        self.unmap()
        for conn, reader in self.connections:
            reader.close()
            conn.close()
        self.connections.clear()
        self.local = threading.local()

    def request(self, line, data=b""):
        if not hasattr(self.local, "channel"):
            conn = socket.socket(socket.AF_UNIX)
            conn.settimeout(120)
            try:
                conn.connect(self.sock)
                self.local.channel = (conn, conn.makefile("rb"))
            except BaseException:
                conn.close()
                raise
            with self.lock:
                self.connections.append(self.local.channel)
        conn, reader = self.local.channel
        wire = (line + "\n").encode()
        conn.sendall(wire)
        if data:
            conn.sendall(data)
        # Never replay an ambiguous write: the server rejects overlapping spans.
        check(reader.readline(1024) == b"OK " + wire, "Keeper rejected request")

    def map_hosts(self, sizes):
        for pool in ("cpu", "shared"):
            wire = f"MAP1 {self.identity} {pool}\n".encode()
            with socket.socket(socket.AF_UNIX) as conn:
                conn.settimeout(30)
                conn.connect(self.sock)
                conn.sendall(wire)
                reply, fds, flags, _ = socket.recv_fds(conn, 1024, 1)
                try:
                    while reply and not reply.endswith(b"\n") and len(reply) < 1024:
                        part = conn.recv(1024-len(reply))
                        check(part, "short mapping reply")
                        reply += part
                    check(reply == b"OK " + wire and len(fds)==1 and not flags & socket.MSG_CTRUNC,
                          "Keeper refused mapping")
                    check(os.fstat(fds[0]).st_size == sizes[pool], "wrong Keeper pool size")
                    self.views[pool] = mmap.mmap(fds[0], sizes[pool], access=mmap.ACCESS_WRITE)
                finally:
                    for fd in fds:
                        os.close(fd)

    def unmap(self):
        for view in self.views.values():
            view.close()
        self.views.clear()

    def write(self, pool, offset, data):
        span = f"{self.identity} {pool} {offset} {len(data)}"
        if pool == "gpu":
            self.request("WRITE1 " + span, data)
            return
        view = self.views[pool]
        check(0 <= offset < offset+len(data) <= len(view), "invalid mapped write")
        self.request("BEGIN1 " + span)
        view[offset:offset+len(data)] = data
        self.request("COMMIT1 " + span)

    def seal(self):
        self.unmap()
        self.request(f"SEAL1 {self.identity}")


def source_records():
    """Read immutable tier source offsets; they are never a Keeper destination plan."""
    data = pathlib.Path(__file__).with_name("direct_plan.xz").read_bytes()
    check(sha(data) == PLAN_SHA, "unexpected source plan")
    manifest, layout, sections = json.loads(lzma.decompress(data))
    return manifest, layout.encode(), sections


def place(manifest, layout, sections, table=TABLE):
    """Repack physical destinations only. Never change source tier, source slice or logical order."""
    check(sha(json.dumps(manifest["summary"], sort_keys=True).encode()) == BASE_PIN, "unexpected base plan")
    raw = table.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == TABLE_PIN, "unexpected residency table")
    promote = {}
    for line in raw.splitlines():
        i, pos, n = map(int, line.split())
        check(i not in promote and 0 <= i < 15360, "expert id")
        promote[i] = (pos, n)
    check(len(promote) == 1021, "expert count")
    result = deepcopy(manifest)
    records = result["records"]
    check(len(records) == 15360, "incomplete source")
    before = dict(cpu=0, gpu=0)
    after = dict(cpu=0, gpu=0)
    for i, row in enumerate(records):
        layer, expert, q, src, n, pool, pos = row
        check((layer, expert) == divmod(i, 384) and src >= 0 and n > 0 and n % 16 == 0, "expert geometry")
        check((pool, q) in (("gpu", 325), ("cpu", 275)) and pos == before[pool], "source layout")
        before[pool] += n
        if i in promote:
            check(pool == "cpu" and promote[i] == (pos, n), "promotion offset or length")
            pool = "gpu"
        row[5:] = [pool, after[pool]]
        after[pool] += n
    check(before == dict(cpu=CPU, gpu=GPU) and after == dict(cpu=CPU-EXTRA, gpu=GPU+EXTRA), "pool sizes")
    digest = hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
    check(digest == "f8ee0dae5122115d2d960c7e53bc7d7287183a1b827bcf833f283f10b9ceec8c", "source record mismatch")
    summary = result["summary"]
    summary.update(after, kind="direct1", gpu_experts=5363, cpu_experts=9997, base_gpu_bytes=GPU,
                   table_sha256=TABLE_PIN, records_sha256=digest, promoted_bytes=EXTRA, base_pin=BASE_PIN)
    summary.pop("gpu_cap_gib")
    counts = [sum(r[5] == "gpu" for r in records[j:j+384]) for j in range(0, 15360, 384)]
    summary.update(per_layer_gpu_min=min(counts), per_layer_gpu_max=max(counts))
    pin = hashlib.sha256(json.dumps(summary, sort_keys=True).encode()).hexdigest()
    route = Route(result, layout, sections, pin)
    route.validate_pools(route.pools)
    body = route.mapping(ABI, "check", LOGICAL).split(chr(10), 1)[1]
    check(sha(body.encode()) == "d5f126d806c0a3d94227e3dbb481c06f80e191e3651758a449cfd1d1a5691dde",
          "physical map mismatch")
    return route, result


def build_direct_route(table=TABLE):
    return place(*source_records(), table)


def build_expert_batches(records: list[list[Any]], max_chunk: int = MAX) -> list[dict[str, Any]]:
    """Coalesce contiguous source bytes; consume destination slices in logical order."""
    batches = []
    cur = None
    for _, _, q, src_off, n, pool, dst_off in records:
        check(0 < n <= max_chunk, "expert exceeds chunk limit")
        if (cur is None or cur["q"] != q or cur["src_off"] + cur["size"] != src_off
                or cur["size"] + n > max_chunk):
            cur = dict(q=q, src_off=src_off, size=0, count=0, slices=[])
            batches.append(cur)
        slices = cur["slices"]
        if slices and slices[-1][0] == pool and slices[-1][1] + slices[-1][2] == dst_off:
            _, offset, length = slices[-1]
            slices[-1] = (pool, offset, length + n)
        else:
            slices.append((pool, dst_off, n))
        cur["size"] += n
        cur["count"] += 1
    return batches


def header(entries, size):
    data = bytearray(struct.pack("<8sIIQBB6s32s", b"BASALTMF", 2, len(entries), size, 0, 0, b"", b""))
    for name, off, n, digest in entries:
        data.extend(struct.pack("<64sQQ32sB15s", name.encode(), off, n, digest, 0, b""))
    check(len(data) <= HEADER_BYTES, "oversized header")
    return bytes(data).ljust(HEADER_BYTES, bytes(1))


def source_url(base, q):
    check(base, "set BASALT_TRUNK_URL to the tier directory or a {file} template")
    if "{file}" in base:
        return base.replace("{file}", TIER_FILES[q])
    u = urlsplit(base)
    return urlunsplit((u.scheme, u.netloc, u.path.rstrip("/")+"/"+TIER_FILES[q], u.query, ""))


class Progress:
    def __init__(self, directory):
        self.path = directory / "progress.json"
        self.start = time.monotonic()
        self.done = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def add(self, n):
        with self.lock:
            self.done += n

    def publish(self):
        elapsed = time.monotonic() - self.start
        with self.lock:
            n = self.done
        record = dict(bytes_done=n, mb_s=n / 1e6 / max(elapsed, .001), elapsed_s=elapsed, **stats())
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(self.path)

    def run(self):
        while not self.stop.wait(2):
            self.publish()


def ordered(pool, fn, items, limit, *, budget, charge):
    """Reserve worst-case live bytes before submission, release after consumption."""
    pending = deque()
    used = 0
    try:
        for item in items:
            size = charge(item)
            check(0 < size <= budget and limit > 0, "range exceeds in-flight budget")
            while pending and (len(pending) >= limit or used + size > budget):
                cost, future = pending.popleft()
                yield future.result()
                del future
                used -= cost
            pending.append((size, pool.submit(fn, item)))
            used += size
        while pending:
            _, future = pending.popleft()
            yield future.result()
            del future
    finally:
        for _, future in pending:
            future.cancel()


def direct_budget(workers):
    return max(2, workers) * MAX


def charge(job):
    length, slices = job[2], job[4]
    # A mixed range must detach GPU fragments from the CPU backing buffer.
    gpu = sum(n for name, _, n in slices if name == "gpu")
    return length + (gpu if gpu != length else 0)


def transfer(keeper, progress, job):
    url, start, length, total, slices, section = job
    data = fetch_range(url, start, length, total=total)
    check(len(data) == length, "short range")
    cursor = 0
    parts = []
    mixed = any(name != "gpu" for name, _, _ in slices)
    for name, offset, n in slices:
        with memoryview(data)[cursor:cursor+n] as piece:
            check(n > 0 and len(piece) == n, "bad destination slice")
            keeper.write(name, offset, piece)
            # Return offsets, not exported mmap views: even failed jobs can unmap.
            parts.append((name, offset, n, (bytes(piece) if mixed else data) if name == "gpu" else None))
        cursor += n
    check(cursor == length, "slice coverage")
    progress.add(length)
    return section, parts


def consume(content, digest, keeper, parts, collect=None):
    count = 0
    for name, offset, n, data in parts:
        if name == "gpu":
            check(len(data) == n, "GPU fragment length")
            content.update(digest, data)
        else:
            with memoryview(keeper.views[name])[offset:offset+n] as view:
                check(len(view) == n, "mapped fragment length")
                content.update(digest, view)
                if collect is not None:
                    collect.extend(view)
        count += n
    return count


def shared_jobs(route, sections, url, total):
    # Round robin across sections; offsets within each section stay monotonic.
    active = deque((name, 0) for name in sections if sections[name]["size_bytes"])
    while active:
        name, at = active.popleft()
        sec = sections[name]
        size = min(MAX, sec["size_bytes"] - at)
        yield (url, sec["offset"] + at, size, total, [("shared", route.shared[name]+at, size)], name)
        if at+size < sec["size_bytes"]:
            active.append((name, at+size))


def stream_direct(
    *,
    sock: pathlib.Path,
    gen: str,
    map_out: pathlib.Path,
    view_out: pathlib.Path,
    meta_out: pathlib.Path,
    table: pathlib.Path = TABLE,
    workers: int,
    plan_only: bool,
) -> dict[str, Any]:
    route, manifest = build_direct_route(table)
    records = manifest["records"]
    exp_batches = build_expert_batches(records, max_chunk=MAX)

    if plan_only:
        return {
            "summary": route.summary,
            "pools": route.pools,
            "keeper_args_shared_file": route.args(),
            "coalesced_batches": len(exp_batches),
            "source_pin": route.pin,
        }

    t0 = time.monotonic()
    print(
        f"[DIRECT_STREAM] summary={json.dumps(route.summary)} pools={route.pools} batches={len(exp_batches)}",
        flush=True,
    )

    base = os.environ.get("BASALT_TRUNK_URL", "")
    base_q = route.summary["base"]
    urls = {q: source_url(base, q) for q in TIER_FILES}
    base_url = urls[base_q]
    base_sections = route.sections
    keeper = Keeper(sock, ABI, gen)
    progress = Progress(meta_out.parent)
    reporter = threading.Thread(target=progress.run, daemon=True)
    reporter.start()
    try:
        keeper.map_hosts(route.pools)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            return _load(pool, workers, keeper, progress, route, exp_batches, base_sections, base_q,
                         base_url, urls, gen, sock, map_out, view_out, meta_out, t0)
    finally:
        progress.stop.set()
        reporter.join()
        keeper.close()
        progress.publish()


def _load(pool, workers, keeper, progress, route, exp_batches, base_sections, base_q,
          base_url, urls, gen, sock, map_out, view_out, meta_out, t0):
    worker = partial(transfer, keeper, progress)

    entries: list[tuple[str, int, int, str]] = []
    kmeta_payloads: dict[str, bytes] = {}
    content = PayloadHash()
    bytes_written = 0
    last_log = time.monotonic()
    total_target = sum(route.pools.values())

    def log_progress(tag: str, force: bool = False) -> None:
        nonlocal last_log
        now = time.monotonic()
        if force or now - last_log >= 10.0:
            gb = bytes_written / (1024**3)
            tot_gb = total_target / (1024**3)
            mb_s = (bytes_written / (1024 * 1024)) / max(0.1, now - t0)
            print(
                f"[DIRECT_STREAM] {tag}: {gb:.2f}/{tot_gb:.2f} GiB ({100.0*bytes_written/total_target:.1f}%) avg={mb_s:.1f} MB/s",
                flush=True,
            )
            last_log = now

    # Experts are disk-free. Let Engram make progress before touching shared storage.
    budget = direct_budget(workers)
    exp_geom_off, exp_geom_size = route.geom["experts"]
    exp_hash = hashlib.sha256()
    exp_done = 0
    phase = time.monotonic()
    jobs = ((urls[b["q"]], b["src_off"], b["size"], SIZES[b["q"]], b["slices"], "experts")
            for b in exp_batches)
    for _, parts in ordered(pool, worker, jobs, 2*workers, budget=budget, charge=charge):
        n = consume(content, exp_hash, keeper, parts)
        del parts
        exp_done += n
        bytes_written += n
        log_progress("experts")
    experts_sha = exp_hash.hexdigest()
    check(exp_done == exp_geom_size and experts_sha == EXPERTS_SHA, "expert content mismatch")
    entries.append(("experts", exp_geom_off, exp_geom_size, experts_sha))
    experts_s = time.monotonic() - phase
    phase = time.monotonic()
    log_progress("experts verified", force=True)

    sections, hashes, collected = {}, {}, {}
    for name, (geom_off, geom_size) in route.geom.items():
        if name == "experts":
            continue
        if name == "experts.layout":
            data = route.layout
            sec_sha = content.digest(data)
            check(len(data) == geom_size and sec_sha == route.summary["layout_sha256"], "layout mismatch")
            keeper.write("shared", route.shared[name], data)
            progress.add(len(data))
            bytes_written += len(data)
            entries.append((name, geom_off, geom_size, sec_sha))
            continue
        sec = base_sections[name]
        check(sec["size_bytes"] == geom_size, "section size mismatch")
        sections[name] = sec
        hashes[name] = hashlib.sha256()
        if name in KMETA_WHITELIST:
            collected[name] = bytearray()
    jobs = shared_jobs(route, sections, base_url, SIZES[base_q])
    for name, parts in ordered(pool, worker, jobs, 2*workers, budget=budget, charge=charge):
        bytes_written += consume(content, hashes[name], keeper, parts, collected.get(name))
        del parts
        log_progress(f"shared:{name}")
    for name, sec in sections.items():
        got_sha = hashes[name].hexdigest()
        check(got_sha == sec["sha256"], f"section SHA mismatch: {name}")
        if name in collected:
            kmeta_payloads[name] = collected[name]
        entries.append((name, *route.geom[name], got_sha))

    # Sort into exact geometry order and write exact 32-byte digests into Basalt v2 header
    geom_order = {name: i for i, name in enumerate(route.geom.keys())}
    entries.sort(key=lambda e: geom_order[e[0]])
    bin_entries = [(name, off, n, bytes.fromhex(digest)) for name, off, n, digest in entries]
    header_bytes = header(bin_entries, route.summary["trunk"])
    header_sha = content.digest(header_bytes)
    check(experts_sha == EXPERTS_SHA and header_sha == HEADER_SHA, "unexpected model content")
    keeper.write("shared", 0, header_bytes)
    progress.add(len(header_bytes))
    bytes_written += len(header_bytes)

    zero_off, zero_len = route.zero
    if zero_len > 0:
        keeper.write("shared", zero_off, b"\x00" * zero_len)
        progress.add(zero_len)
        bytes_written += zero_len

    # 3. Seal Keeper, write MAP and KMeta1 meta_view
    check(bytes_written == total_target, "incomplete transfer")
    check(content.bytes == bytes_written-zero_len, "direct content hash coverage")
    keeper.seal()
    shared_s = time.monotonic() - phase
    mapping = route.mapping(ABI, gen, LOGICAL).encode("ascii")
    map_out.parent.mkdir(parents=True, exist_ok=True)
    with map_out.open("xb") as out:
        out.write(mapping)
    map_sha = sha(mapping)

    ordered_kmeta = [kmeta_payloads[name] for name in route.geom.keys() if name in kmeta_payloads]
    prefix = f"KMeta1 {ABI} {gen} {route.pin} {map_sha} {LOGICAL}\n".encode("ascii")
    raw_view = prefix + header_bytes + b"".join(ordered_kmeta)
    with view_out.open("xb") as out:
        out.write(raw_view)
    view_sha = sha(raw_view)

    result = {
        "abi": ABI,
        "gen": gen,
        "socket": str(sock),
        "logical_model": LOGICAL,
        "map_path": str(map_out),
        "map_sha256": map_sha,
        "meta_view_path": str(view_out),
        "meta_view_sha256": view_sha,
        "source_sha256": route.pin,
        "header_sha256": header_sha,
        "experts_sha256": experts_sha,
        "experts_bytes": exp_done,
        "experts_s": experts_s, "shared_s": shared_s,
        "coalesced_batches": len(exp_batches), "inflight_limit": budget,
        "summary": route.summary,
        "pools": route.pools,
        "total_bytes_written": bytes_written,
        "hash_bytes_total": content.bytes,
        "payload_bytes_total": bytes_written-zero_len,
        **stats(),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "avg_mb_s": round((bytes_written / (1024 * 1024)) / max(0.1, time.monotonic() - t0), 2),
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with meta_out.open("x", encoding="utf-8") as out:
        print(json.dumps(result, indent=2), file=out)
    print("[DIRECT_STREAM] SEALED_AND_READY:", json.dumps(result, ensure_ascii=False), flush=True)
    return result
