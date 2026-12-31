"""Fixed direct-resident H2v2 loader. Set BASALT_TRUNK_URL to a tier directory or {file} URL template."""
import argparse
import sys
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import re

TABLE = Path(__file__).resolve().parents[2] / "data/experts.tsv"
TABLE_PIN = "73fbc337430e31b78f8c16ecf8495d967557bf4890f6d183c8fd735a4e18fae9"
BASE_PIN = "585778780ecf07aa14f51c26951d7e7baaec07f7c9dc7e13e8067308667e0606"
GPU, CPU, EXTRA = 64418792448, 132491553792, 12298151424
ABI = "direct1-" + TABLE_PIN


def require(ok, why):
    if not ok:
        raise ValueError(why)


def place(base, manifest, table=TABLE):
    """Repack physical destinations only. Never change source tier, source slice or logical order."""
    require(base.pin == BASE_PIN, "unexpected base plan")
    raw = table.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TABLE_PIN, "unexpected residency table")
    promote = {}
    for line in raw.splitlines():
        i, pos, n = map(int, line.split())
        require(i not in promote and 0 <= i < 15360, "expert id")
        promote[i] = (pos, n)
    require(len(promote) == 1021, "expert count")
    result = deepcopy(manifest)
    records = result["records"]
    require(len(records) == 15360, "incomplete source")
    before = dict(cpu=0, gpu=0)
    after = dict(cpu=0, gpu=0)
    for i, row in enumerate(records):
        layer, expert, q, src, n, pool, pos = row
        require((layer, expert) == divmod(i, 384) and src >= 0 and n > 0 and n % 16 == 0, "expert geometry")
        require((pool, q) in (("gpu", 325), ("cpu", 275)) and pos == before[pool], "source layout")
        before[pool] += n
        if i in promote:
            require(pool == "cpu" and promote[i] == (pos, n), "promotion offset or length")
            pool = "gpu"
        row[5:] = [pool, after[pool]]
        after[pool] += n
    require(before == dict(cpu=CPU, gpu=GPU) and after == dict(cpu=CPU-EXTRA, gpu=GPU+EXTRA), "pool sizes")
    digest = hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
    require(digest == "f8ee0dae5122115d2d960c7e53bc7d7287183a1b827bcf833f283f10b9ceec8c", "source record mismatch")
    summary = result["summary"]
    summary.update(after, kind="direct1", gpu_experts=5363, cpu_experts=9997, base_gpu_bytes=GPU,
                   table_sha256=TABLE_PIN, records_sha256=digest, promoted_bytes=EXTRA, base_pin=BASE_PIN)
    summary.pop("gpu_cap_gib")
    counts = [sum(r[5] == "gpu" for r in records[j:j+384]) for j in range(0, 15360, 384)]
    summary.update(per_layer_gpu_min=min(counts), per_layer_gpu_max=max(counts))
    pin = hashlib.sha256(json.dumps(summary, sort_keys=True).encode()).hexdigest()
    route = type(base)(result, base.layout, base.sections, pin)
    route.validate_pools(route.pools)
    require(route.starts == base.starts and route.geom == base.geom, "logical model changed")
    return route, result


def loader(table=TABLE):
    # A private module instance preserves the legacy loader for experiments in the same process.
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    spec = importlib.util.spec_from_file_location("direct_stream", Path(__file__).with_name("direct_stream.py"))
    stream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stream)
    build = stream.build_h2v2_route

    def fixed(**kwargs):
        route, result = place(*build(**kwargs), table)
        body = route.mapping(ABI, "check", stream.LOGICAL).split(chr(10), 1)[1]
        require(stream.sha(body.encode()) == "d5f126d806c0a3d94227e3dbb481c06f80e191e3651758a449cfd1d1a5691dde",
                "physical map mismatch")
        return route, result
    class DirectKeeper(stream.Keeper):
        def write(self, pool, offset, data):
            self.request(f"WRITE1 {self.identity} {pool} {offset} {len(data)} {stream.sha(data)}", data)

        def seal(self):
            self.request(f"SEAL1 {self.identity}")

    stream.Keeper = DirectKeeper
    stream.build_h2v2_route = fixed
    stream.ABI = ABI
    return stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--gen")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    require(__debug__ and 1 <= args.workers <= 16, "loader requires assertions and 1..16 workers")
    stream = loader(args.table)
    common = dict(gpu_gib=60, hot_q=325, cold_q=275, workers=args.workers)
    if args.plan_only:
        plan = stream.stream_h2v2(**common, sock=None, gen=None, map_out=None, view_out=None, meta_out=None, plan_only=True)
        print(json.dumps(dict(plan, abi=ABI), sort_keys=True))
        return
    root = args.directory
    require(root and root.is_absolute() and root.is_dir() and args.gen and
            re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", args.gen), "private generation directory and --gen required")
    paths = [root / name for name in ("map", "meta_view", "stream_meta.json")]
    require(all(not p.exists() and not p.is_symlink() for p in paths), "never replace a generation")
    require((root / "s").is_socket(), "start the matching direct Keeper first")
    stream.stream_h2v2(**common, sock=root / "s", gen=args.gen, map_out=paths[0], view_out=paths[1],
                       meta_out=paths[2], plan_only=False)


if __name__ == "__main__":
    main()
