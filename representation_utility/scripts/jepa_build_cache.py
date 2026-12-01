"""Preprocess every volume in outputs/file_index.parquet once, for scripts/jepa3d.py.

Each volume -> outputs/jepa_cache/<image_id>.npz: z-scored 128^3 at 2 mm (float16, compressed) plus the
head-token mask. A machine with this cache and file_index.parquet never reads the original NIfTI files,
so this is how the data goes to the GPU server (see scripts/jepa_sync.sh).

  python scripts/jepa_build_cache.py              # build missing entries (~0.1 s/volume/process)
  python scripts/jepa_build_cache.py --check      # only report what is missing
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import OUT  # noqa: E402
from jepa3d import cache_path, load_index, prepare_volume, write_cache  # noqa: E402


def build_one(path, out):
    x, fg = prepare_volume(path)
    write_cache(out, x, fg)
    return int(fg.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(OUT / "jepa_cache"))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    df = load_index()
    todo = [(r.path, cache_path(cache, r.image_id)) for r in df.itertuples()
            if not cache_path(cache, r.image_id).exists()]
    print(f"{len(df)} volumes, {len(df) - len(todo)} cached, {len(todo)} missing -> {cache}")
    if args.check or not todo:
        size = sum(f.stat().st_size for f in cache.glob("*.npz")) / 1e9
        print(f"cache size {size:.1f} GB")
        return

    t0, failed = time.time(), []
    with ProcessPoolExecutor(args.procs) as pool:
        futs = {pool.submit(build_one, p, o): p for p, o in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                n = f.result()
                if n == 0:
                    print(f"warning: no head tokens in {futs[f]}", flush=True)
            except Exception as e:  # keep going; report at the end
                failed.append((futs[f], repr(e)))
            if k % 200 == 0 or k == len(todo):
                print(f"{k}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    size = sum(f.stat().st_size for f in cache.glob("*.npz")) / 1e9
    print(f"done: cache size {size:.1f} GB, {len(failed)} failed")
    for p, e in failed:
        print("  FAILED", p, e)


if __name__ == "__main__":
    main()
