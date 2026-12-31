"""Direct1 Keeper loader. Set BASALT_TRUNK_URL to a tier directory or {file} URL template."""
import argparse
from pathlib import Path
import json
import re
import sys

# Direct script execution also works with an isolated (-I) interpreter.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from direct_stream import ABI, TABLE, TABLE_PIN, check, stream_direct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--gen")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    check(__debug__ and 1 <= args.workers <= 16, "loader requires assertions and 1..16 workers")
    common = dict(table=args.table, workers=args.workers)
    if args.plan_only:
        plan = stream_direct(**common, sock=None, gen=None, map_out=None, view_out=None, meta_out=None, plan_only=True)
        print(json.dumps(dict(plan, abi=ABI), sort_keys=True))
        return
    root = args.directory
    check(root and root.is_absolute() and root.is_dir() and args.gen and
            re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", args.gen), "private generation directory and --gen required")
    paths = [root / name for name in ("map", "meta_view", "stream_meta.json")]
    check(all(not p.exists() and not p.is_symlink() for p in paths), "never replace a generation")
    check((root / "s").is_socket(), "start the matching direct Keeper first")
    stream_direct(**common, sock=root / "s", gen=args.gen, map_out=paths[0], view_out=paths[1],
                  meta_out=paths[2], plan_only=False)


if __name__ == "__main__":
    main()
