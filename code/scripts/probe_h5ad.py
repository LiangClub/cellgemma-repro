"""在 212 容器里探测 h5ad 结构（避免命令行引号地狱）：python probe_h5ad.py <path>."""
import sys

import h5py


def main(path: str) -> None:
    with h5py.File(path, "r") as f:
        print("shape:", f["shape"][:].tolist() if "shape" in f else "?")
        print("obs keys:", list(f["obs"].keys()))
        if "var" in f:
            print("var keys:", list(f["var"].keys()))
        if "X" in f:
            print("X type:", type(f["X"]).__name__)
        else:
            print("X keys:", list(f.keys()))
        for k in ("layers", "obsm", "uns"):
            if k in f:
                print(f"{k}:", list(f[k].keys())[:12])


if __name__ == "__main__":
    main(sys.argv[1])
