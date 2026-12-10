"""Precompute (or regenerate) the cached Lyapunov map.

Usage:  python scripts/compute_map.py [--force]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dp import lyapunov  # noqa: E402


def main():
    force = "--force" in sys.argv
    if not force and lyapunov.load_map() is not None:
        print(f"Cache is up to date: {lyapunov.CACHE_PATH}")
        return
    t0 = time.time()
    lam = lyapunov.compute_map(lambda _, f: print(f"\r{f * 100:5.1f}%", end="", flush=True))
    lyapunov.save_map(lam)
    print(f"\nSaved {lam.shape} map to {lyapunov.CACHE_PATH} in {time.time() - t0:.1f} s")
    print(f"min {lam.min():.3f}  max {lam.max():.3f}  median {float(sorted(lam.ravel())[lam.size // 2]):.3f}")


if __name__ == "__main__":
    main()
