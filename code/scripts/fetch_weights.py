"""G0 权重获取与完整性校验（只依赖 requests，不需要 huggingface_hub）。

为什么不用 huggingface-cli
--------------------------
1. 国内/内网常常只能访问镜像，hf_hub 的 endpoint 处理容易出坑；
2. 我们需要**可复现的完整性证据**：把每个文件的 sha256 落进 manifest，
   下次换机器/换时间可以重算比对，而不是"下载完就当它对"。

LFS 文件（3 个 7.7GB shard、decoder 权重）的 sha256 由 HF API 的 lfs.oid 给出，
这是真正的端到端校验；小文件（config/tokenizer）API 不给 sha256，首次下载时
本地计算并记录，之后按记录比对。

用法
----
    # 看有哪些文件（不下载）
    python scripts/fetch_weights.py list

    # 先看计划再动手
    python scripts/fetch_weights.py download --dry-run

    # 只下必需的（config + tokenizer + 一个 decoder + 一个 shard）
    python scripts/fetch_weights.py download --include "*.json" --include "tokenizer.json" \
        --include "decoders/k562/*" --include "model-00001-of-00003.safetensors"

    # 校验已有文件
    python scripts/fetch_weights.py verify

镜像：默认 https://hf-mirror.com，可用 --endpoint 或环境变量 HF_ENDPOINT 覆盖。
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

REPO = "google/cellgemma-e4b"
DEFAULT_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
CHUNK = 8 << 20  # 8 MiB


def api_tree(endpoint: str, repo: str, revision: str = "main") -> list[dict]:
    url = f"{endpoint}/api/models/{repo}/tree/{revision}?recursive=true"
    r = requests.get(url, timeout=60)
    if r.status_code != 200:
        raise SystemExit(f"读取文件列表失败 [{r.status_code}]: {url}\n{r.text[:400]}")
    entries = r.json()
    out = []
    for e in entries:
        if e.get("type") != "file":
            continue
        lfs = e.get("lfs") or {}
        out.append(
            {
                "path": e["path"],
                "size": int(e.get("size", lfs.get("size", 0))),
                "sha256": lfs.get("oid"),  # 仅 LFS 文件有
            }
        )
    return sorted(out, key=lambda x: x["path"])


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.2f}{unit}"
        n /= 1024
    return f"{n:.2f}TB"


def sha256_file(path: Path, limit: float | None = None) -> str:
    h = hashlib.sha256()
    read = 0
    with path.open("rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
            read += len(b)
            if limit is not None and read >= limit:
                break
    return h.hexdigest()


def matches(path: str, patterns: list[str] | None) -> bool:
    if not patterns:
        return True
    return any(fnmatch.fnmatch(path, p) or fnmatch.fnmatch(path, p.rstrip("/") + "/*") for p in patterns)


def cmd_list(args) -> int:
    files = api_tree(args.endpoint, args.repo)
    total = sum(f["size"] for f in files)
    print(f"{args.repo} @ {args.endpoint}  共 {len(files)} 个文件, {human(total)}\n")
    for f in files:
        tag = "lfs" if f["sha256"] else "   "
        print(f"  {tag} {human(f['size']):>10}  {f['path']}")
    print(f"\n合计 {human(total)}；其中 LFS 文件可用 sha256 校验。")
    return 0


def cmd_download(args) -> int:
    files = [f for f in api_tree(args.endpoint, args.repo) if matches(f["path"], args.include)]
    if not files:
        print("没有文件匹配 --include，退出。", file=sys.stderr)
        return 2

    out = Path(args.out)
    total = sum(f["size"] for f in files)
    print(f"计划下载 {len(files)} 个文件, {human(total)} → {out}")
    for f in files:
        print(f"  {human(f['size']):>10}  {f['path']}")
    if args.dry_run:
        print("\n--dry-run：未下载任何文件。")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.setdefault("repo", args.repo)
    manifest.setdefault("files", {})

    for f in files:
        dest = out / f["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == f["size"]:
            print(f"[skip] {f['path']} 已完整")
        else:
            _download_one(args.endpoint, args.repo, f, dest)

        local = sha256_file(dest)
        if not f["sha256"]:
            local_short = local
        else:
            local_short = local
        manifest["files"][f["path"]] = {
            "size": f["size"],
            "sha256": local,
            "api_sha256": f["sha256"],
            "verified": (f["sha256"] is None) or (local == f["sha256"]),
        }
        if f["sha256"] and local != f["sha256"]:
            print(f"  !! sha256 不匹配: {f['path']}", file=sys.stderr)

    manifest["fetched_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest["endpoint"] = args.endpoint
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    bad = [p for p, m in manifest["files"].items() if not m["verified"]]
    print(f"\n完成。manifest: {manifest_path}")
    if bad:
        print(f"校验失败 {len(bad)} 个: {bad}", file=sys.stderr)
        return 1
    return 0


def _download_one(endpoint: str, repo: str, f: dict, dest: Path, retries: int = 3) -> None:
    url = f"{endpoint}/{repo}/resolve/main/{f['path']}"
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0

    for attempt in range(1, retries + 1):
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=120, allow_redirects=True) as r:
                if r.status_code == 416:  # 已经下全了
                    break
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                mode = "ab" if (have and r.status_code == 206) else "wb"
                if mode == "wb":
                    have = 0
                done = have
                t0 = time.time()
                with part.open(mode) as fh:
                    for chunk in r.iter_content(CHUNK):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        done += len(chunk)
                        if f["size"]:
                            pct = done / f["size"] * 100
                            speed = done / max(time.time() - t0, 1e-9)
                            print(
                                f"\r  {f['path']}  {pct:5.1f}%  {human(done)}/{human(f['size'])}"
                                f"  {human(speed)}/s   ",
                                end="",
                                flush=True,
                            )
            print()
            if part.stat().st_size == f["size"] or not f["size"]:
                part.replace(dest)
                return
            have = part.stat().st_size
            print(f"  不完整（{have}/{f['size']}），继续续传…")
        except Exception as e:  # noqa: BLE001
            print(f"\n  第 {attempt} 次失败: {e}")
            if attempt == retries:
                raise SystemExit(f"下载失败: {f['path']}") from e
            time.sleep(2 * attempt)


def cmd_verify(args) -> int:
    out = Path(args.out)
    manifest_path = out / "manifest.json"
    if not manifest_path.exists():
        print(f"找不到 {manifest_path}，先跑 download。", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded = manifest.get("files", {})
    if not recorded:
        print("manifest 里没有文件记录。", file=sys.stderr)
        return 2

    ok = bad = missing = 0
    for path, meta in sorted(recorded.items()):
        p = out / path
        if not p.exists():
            print(f"  [missing] {path}")
            missing += 1
            continue
        size = p.stat().st_size
        if size != meta["size"]:
            print(f"  [size]    {path}  {size} != {meta['size']}")
            bad += 1
            continue
        digest = sha256_file(p)
        if digest != meta["sha256"]:
            print(f"  [sha256]  {path}")
            bad += 1
        else:
            ok += 1

    print(f"\n校验结果: 通过 {ok} / 不匹配 {bad} / 缺失 {missing}")
    if manifest.get("api_sha256_missing"):
        print("提示：非 LFS 文件没有上游 sha256，只能与首次下载时的本地记录比对。")
    return 0 if bad == 0 and missing == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CellGemma 权重下载与校验")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--out", default="model/weights")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="列出仓库文件")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("download", help="下载（支持续传与 sha256 校验）")
    p.add_argument("--include", action="append", help="glob，可多次指定；不指定=全部")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("verify", help="对已有文件重算 sha256")
    p.set_defaults(func=cmd_verify)

    args = ap.parse_args(argv)
    args.repo = args.repo
    args.endpoint = args.endpoint.rstrip("/")
    args.out = args.out
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
