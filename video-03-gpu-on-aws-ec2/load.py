"""Bounded GPU load for monitoring; not a performance benchmark."""
import argparse
import time
import torch

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=8192)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    if not 1 <= args.size <= 8192 or not 1 <= args.iterations <= 1000:
        parser.error("size must be 1–8192 and iterations 1–1000")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable: run gpu-smoke-test.py first")
    free, _ = torch.cuda.mem_get_info()
    estimate = 3 * args.size**2 * 4
    if estimate > free // 2:
        raise SystemExit("Insufficient free VRAM margin; reduce --size")
    x = torch.randn((args.size, args.size), device="cuda")
    y = torch.empty_like(x)
    torch.cuda.synchronize()
    start = time.monotonic()
    for _ in range(args.iterations):
        torch.mm(x, x, out=y)
    torch.cuda.synchronize()
    print(f"Done: {args.iterations} matrix multiplications in {time.monotonic()-start:.2f}s")

if __name__ == "__main__":
    main()
