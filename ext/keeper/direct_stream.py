# SPDX-License-Identifier: MPL-2.0
"""Fixed H2-v2 layout and standard-library HTTP/1.1 Range transport."""
from __future__ import annotations

import concurrent.futures
import hashlib
import http.client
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
from urllib.parse import urljoin, urlsplit, urlunsplit

MAX = 32 << 20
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
ABI = "k1124"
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

    def args(self, shared_file=False):
        kinds = dict(cpu="host", gpu="gpu", shared="file" if shared_file else "host")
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
        self.validate_pools(self.pools)
        check(re.fullmatch(r"[!-~]+", path), "bad logical path")
        lines = [f"{abi} {gen}"]
        for off, n, pool, dest in self.map:
            lines.append(f"{path} {off} {n} {pool} {self.zero[0] if dest is None else dest}")
        return "\n".join(lines) + "\n"


class Keeper:
    def __init__(self, sock, abi, gen):
        check(all(re.fullmatch(r"[A-Za-z0-9_.-]+", v) for v in (abi, gen)), "identity")
        self.sock, self.identity = str(sock), f"{abi} {gen}"

    def request(self, line, data=b""):
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(120)
            conn.connect(self.sock)
            wire = (line + "\n").encode()
            conn.sendall(wire)
            if data:
                conn.sendall(data)
            with conn.makefile("rb") as source:
                check(source.readline(1024) == b"OK " + wire, "Keeper rejected request")

    def write(self, pool, offset, data):
        self.request(f"WRITE {self.identity} {pool} {offset} {len(data)} {sha(data)}", data)

    def seal(self):
        self.request(f"SEAL {self.identity}")


def build_h2v2_route(gpu_gib=60, hot_q=325, cold_q=275):
    check((gpu_gib, hot_q, cold_q) == (60, 325, 275), "unsupported source plan")
    # Frozen layout, geometry, source sections and records. No URLs or model payload.
    data = pathlib.Path(__file__).with_name("direct_plan.xz").read_bytes()
    check(sha(data) == PLAN_SHA, "unexpected H2-v2 plan")
    manifest, layout, sections = json.loads(lzma.decompress(data))
    pin = sha(json.dumps(manifest["summary"], sort_keys=True).encode())
    return Route(manifest, layout.encode(), sections, pin), manifest


def build_expert_batches(records: list[list[Any]], max_chunk: int = MAX) -> list[dict[str, Any]]:
    """Coalesce consecutive records that share (tier, contiguous src, same pool, contiguous dst) up to max_chunk."""
    batches: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for layer, exp, q, src_off, n, pool, dst_off in records:
        if (
            cur is not None
            and cur["q"] == q
            and cur["pool"] == pool
            and cur["src_end"] == src_off
            and cur["dst_end"] == dst_off
            and (cur["size"] + n) <= max_chunk
        ):
            cur["src_end"] += n
            cur["dst_end"] += n
            cur["size"] += n
            cur["count"] += 1
        else:
            if cur is not None:
                batches.append(cur)
            cur = {
                "q": q,
                "file": TIER_FILES[q],
                "src_off": src_off,
                "src_end": src_off + n,
                "pool": pool,
                "dst_off": dst_off,
                "dst_end": dst_off + n,
                "size": n,
                "count": 1,
            }
    if cur is not None:
        batches.append(cur)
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


_sessions = threading.local()


def fetch_range(url, start, length, retries=12, *, total=None):
    """Reissue just the unfinished interval; never replay a partial Keeper write."""
    check(start >= 0 and 0 < length <= MAX and retries >= 0, "invalid range")
    data = bytearray(length)
    end = start + length - 1
    done = 0
    for attempt in range(retries+1):
        target = url
        conn = None
        try:
            for _ in range(6):
                u = urlsplit(target)
                check(u.scheme in ("http", "https") and u.hostname and not u.username and not u.password,
                      "invalid download address")
                origin = (u.scheme, u.hostname, u.port)
                conn = getattr(_sessions, "conn", None)
                if not conn or _sessions.origin != origin:
                    if conn:
                        conn.close()
                    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
                    conn = _sessions.conn = cls(u.hostname, u.port, timeout=45)
                    _sessions.origin = origin
                headers = {"Range": f"bytes={start+done}-{end}", "Accept-Encoding": "identity"}
                token = os.environ.get("BASALT_DOWNLOAD_TOKEN")
                if token and u.netloc == urlsplit(url).netloc and u.scheme == urlsplit(url).scheme:
                    check(u.scheme == "https" and not any(c.isspace() for c in token), "token requires HTTPS and no whitespace")
                    headers["Authorization"] = "Bearer " + token
                conn.request("GET", urlunsplit(("", "", u.path or "/", u.query, "")), headers=headers)
                with conn.getresponse() as response:
                    if response.status in (301, 302, 303, 307, 308):
                        conn.close()
                        target = urljoin(target, response.getheader("Location", ""))
                        check(not (u.scheme == "https" and urlsplit(target).scheme != "https"), "insecure redirect")
                        continue
                    if response.status in (408, 429) or response.status >= 500:
                        raise OSError("temporary download failure")
                    check(response.status == 206, f"expected HTTP 206, got {response.status}")
                    span = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", response.getheader("Content-Range", ""))
                    check(span and tuple(map(int, span.groups()[:2])) == (start+done, end)
                          and int(span[3]) > end and (total is None or int(span[3]) == total), "wrong Content-Range")
                    check(response.getheader("Content-Encoding", "identity") == "identity", "encoded download")
                    check(response.getheader("Content-Length") in (None, str(length-done)), "wrong Content-Length")
                    while done < length:
                        chunk = response.read1(min(1 << 20, length-done))
                        if not chunk:
                            raise EOFError
                        data[done:done+len(chunk)] = chunk
                        done += len(chunk)
                    if response.length is None:
                        conn.close()
                    return data
            raise ValueError("too many redirects")
        except (http.client.HTTPException, OSError, EOFError):
            if conn:
                conn.close()
            if attempt == retries:
                raise RuntimeError(f"download failed at byte {start+done}") from None
            time.sleep(min(8, 0.25 * 2**attempt))


def stream_h2v2(
    *,
    sock: pathlib.Path,
    gen: str,
    map_out: pathlib.Path,
    view_out: pathlib.Path,
    meta_out: pathlib.Path,
    gpu_gib: int,
    hot_q: int,
    cold_q: int,
    workers: int,
    plan_only: bool,
) -> dict[str, Any]:
    route, manifest = build_h2v2_route(gpu_gib=gpu_gib, hot_q=hot_q, cold_q=cold_q)
    records = manifest["records"]
    exp_batches = build_expert_batches(records, max_chunk=MAX)

    if plan_only:
        return {
            "summary": route.summary,
            "pools": route.pools,
            "keeper_args_shared_file": route.args(shared_file=True),
            "coalesced_batches": len(exp_batches),
            "source_pin": route.pin,
        }

    t0 = time.monotonic()
    print(
        f"[H2V2_STREAM] summary={json.dumps(route.summary)} pools={route.pools} batches={len(exp_batches)}",
        flush=True,
    )

    base = os.environ.get("BASALT_TRUNK_URL", "")
    base_q = route.summary["base"]
    urls = {q: source_url(base, q) for q in TIER_FILES}
    base_url = urls[base_q]
    base_sections = route.sections
    keeper = Keeper(sock, ABI, gen)

    entries: list[tuple[str, int, int, str]] = []
    kmeta_payloads: dict[str, bytes] = {}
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
                f"[H2V2_STREAM] {tag}: {gb:.2f}/{tot_gb:.2f} GiB ({100.0*bytes_written/total_target:.1f}%) avg={mb_s:.1f} MB/s",
                flush=True,
            )
            last_log = now

    # 1. Non-expert shared sections + experts.layout
    for name, (geom_off, geom_size) in route.geom.items():
        if name == "experts":
            continue
        if name == "experts.layout":
            data = route.layout
            assert len(data) == geom_size
            sec_sha = sha(data)
            assert sec_sha == route.summary["layout_sha256"]
            keeper.write("shared", route.shared[name], data)
            bytes_written += len(data)
            entries.append((name, geom_off, geom_size, sec_sha))
            log_progress(f"section {name}", force=True)
            continue

        sec = base_sections[name]
        assert sec["size_bytes"] == geom_size
        src_start = sec["offset"]
        dst_base = route.shared[name]
        chunk_specs = []
        off = 0
        while off < geom_size:
            n = min(MAX, geom_size - off)
            chunk_specs.append((off, n))
            off += n
        h = hashlib.sha256()
        collect = bytearray() if name in KMETA_WHITELIST else None
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, max(1, len(chunk_specs)))) as pool:
            inflight: list[tuple[int, int, concurrent.futures.Future]] = []
            it = iter(chunk_specs)
            window = min(workers, 12)
            for _ in range(window):
                try:
                    co, cn = next(it)
                    inflight.append((co, cn, pool.submit(fetch_range, base_url, src_start + co, cn, total=SIZES[base_q])))
                except StopIteration:
                    break
            while inflight:
                co, cn, fut = inflight.pop(0)
                try:
                    nco, ncn = next(it)
                    inflight.append((nco, ncn, pool.submit(fetch_range, base_url, src_start + nco, ncn, total=SIZES[base_q])))
                except StopIteration:
                    pass
                data = fut.result()
                h.update(data)
                if collect is not None:
                    collect.extend(data)
                keeper.write("shared", dst_base + co, data)
                bytes_written += len(data)
                log_progress(f"shared:{name}")
        got_sha = h.hexdigest()
        if got_sha != sec["sha256"]:
            raise RuntimeError(f"section SHA mismatch {name}: got={got_sha} want={sec['sha256']}")
        if collect is not None:
            kmeta_payloads[name] = bytes(collect)
        entries.append((name, geom_off, geom_size, got_sha))
        log_progress(f"shared:{name} VERIFIED", force=True)

    # 2. All 15,360 per-layer interleaved experts (3.250 GPU + 2.750 CPU)
    exp_geom_off, exp_geom_size = route.geom["experts"]
    exp_hash = hashlib.sha256()
    exp_done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        inflight_e: list[tuple[dict[str, Any], concurrent.futures.Future]] = []
        it_e = iter(exp_batches)
        window = min(workers, 16)
        for _ in range(window):
            try:
                b = next(it_e)
                inflight_e.append((b, pool.submit(fetch_range, urls[b["q"]], b["src_off"], b["size"], total=SIZES[b["q"]])))
            except StopIteration:
                break
        while inflight_e:
            b, fut = inflight_e.pop(0)
            try:
                nb = next(it_e)
                inflight_e.append((nb, pool.submit(fetch_range, urls[nb["q"]], nb["src_off"], nb["size"], total=SIZES[nb["q"]])))
            except StopIteration:
                pass
            data = fut.result()
            exp_hash.update(data)
            keeper.write(b["pool"], b["dst_off"], data)
            exp_done += len(data)
            bytes_written += len(data)
            log_progress("experts")
    assert exp_done == exp_geom_size
    experts_sha = exp_hash.hexdigest()
    entries.append(("experts", exp_geom_off, exp_geom_size, experts_sha))
    log_progress(f"experts VERIFIED sha={experts_sha}", force=True)

    # Sort into exact geometry order and write exact 32-byte digests into Basalt v2 header
    geom_order = {name: i for i, name in enumerate(route.geom.keys())}
    entries.sort(key=lambda e: geom_order[e[0]])
    bin_entries = [(name, off, n, bytes.fromhex(digest)) for name, off, n, digest in entries]
    header_bytes = header(bin_entries, route.summary["trunk"])
    check(experts_sha == EXPERTS_SHA and sha(header_bytes) == HEADER_SHA, "unexpected model content")
    keeper.write("shared", 0, header_bytes)
    bytes_written += len(header_bytes)

    zero_off, zero_len = route.zero
    if zero_len > 0:
        keeper.write("shared", zero_off, b"\x00" * zero_len)
        bytes_written += zero_len

    # 3. Seal Keeper, write MAP and KMeta1 meta_view
    check(bytes_written == total_target, "incomplete transfer")
    keeper.seal()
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
        "header_sha256": sha(header_bytes),
        "experts_sha256": experts_sha,
        "experts_bytes": exp_done,
        "summary": route.summary,
        "pools": route.pools,
        "total_bytes_written": bytes_written,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "avg_mb_s": round((bytes_written / (1024 * 1024)) / max(0.1, time.monotonic() - t0), 2),
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with meta_out.open("x", encoding="utf-8") as out:
        print(json.dumps(result, indent=2), file=out)
    print("[H2V2_STREAM] SEALED_AND_READY:", json.dumps(result, ensure_ascii=False), flush=True)
    return result
