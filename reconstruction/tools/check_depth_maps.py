#!/usr/bin/env python3
"""Remove incomplete PatchMatch outputs before patch_match_stereo is (re)started.

COLMAP skips every image whose depth map AND normal map files already exist, without checking them.
A job killed while writing (Slurm preemption/requeue, node failure) can leave a truncated file that
would then be skipped and later break or degrade fusion. Each file is "W&H&C&" + W*H*C float32;
a pair where either file is missing or has the wrong size is deleted, so COLMAP recomputes it.

  check_depth_maps.py <dense/stereo dir> [--dry-run]
"""
import os
import sys


def complete(path, channels):
    try:
        with open(path, "rb") as f:
            head = f.read(64)
        w, h, c = (int(x) for x in head.split(b"&")[:3])
        hlen = len(b"%d&%d&%d&" % (w, h, c))
        return c == channels and os.path.getsize(path) == hlen + 4 * w * h * c
    except (OSError, ValueError):
        return False


def main():
    stereo = sys.argv[1]
    dry = "--dry-run" in sys.argv[2:]
    dmaps = os.path.join(stereo, "depth_maps")
    ok = bad = 0
    for root, _, files in os.walk(dmaps):
        for name in files:
            if not name.endswith(".bin"):
                continue
            d = os.path.join(root, name)
            n = os.path.join(stereo, "normal_maps", os.path.relpath(d, dmaps))
            if complete(d, 1) and complete(n, 3):
                ok += 1
                continue
            bad += 1
            print(("would remove " if dry else "removing incomplete ") + os.path.relpath(d, dmaps))
            if not dry:
                for p in (d, n):
                    if os.path.exists(p):
                        os.remove(p)
    print(f"depth maps: {ok} complete, {bad} incomplete{' (dry run)' if dry else ' removed'}")


if __name__ == "__main__":
    main()
