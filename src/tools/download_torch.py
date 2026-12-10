# -*- coding: utf-8 -*-
"""多线程分段下载 torch/torchvision wheel（阿里云 cu128 镜像）。

下载到 D:/Development/torch_wheels/，支持断点续传。
用法: python download_torch.py
"""
import os
import time
import concurrent.futures

import requests

BASE = "https://mirrors.aliyun.com/pytorch-wheels/cu128/"
OUT_DIR = r"D:\Development\torch_wheels"
FILES = [
    ("torch-2.7.1+cu128-cp311-cp311-win_amd64.whl", "torch-2.7.1%2Bcu128-cp311-cp311-win_amd64.whl"),
    ("torchvision-0.22.1+cu128-cp311-cp311-win_amd64.whl", "torchvision-0.22.1%2Bcu128-cp311-cp311-win_amd64.whl"),
]
THREADS = 8


def download_file(name, url_name):
    url = BASE + url_name
    out = os.path.join(OUT_DIR, name)
    os.makedirs(OUT_DIR, exist_ok=True)

    head = requests.head(url, allow_redirects=True, timeout=30)
    total = int(head.headers.get("Content-Length", 0))
    print(f"\n[{name}] 总大小: {total/1e9:.2f} GB")

    if total < 50 * 1024 * 1024:  # 小于 50MB 直接单线程
        r = requests.get(url, stream=True, timeout=60)
        with open(out, "wb") as f:
            for c in r.iter_content(1024 * 1024):
                f.write(c)
        print(f"[{name}] 完成: {os.path.getsize(out)/1e6:.1f} MB")
        return

    N = THREADS
    chunk = total // N

    def dl(i):
        start = i * chunk
        end = (i + 1) * chunk - 1 if i < N - 1 else total - 1
        part = out + f".part{i}"
        if os.path.exists(part):
            got = os.path.getsize(part)
            if got == end - start + 1:
                return
            start += got
        headers = {"Range": f"bytes={start}-{end}"}
        r = requests.get(url, headers=headers, stream=True, timeout=120)
        mode = "ab" if os.path.exists(part) else "wb"
        with open(part, mode) as f:
            for c in r.iter_content(1024 * 1024):
                f.write(c)

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=N) as ex:
        list(ex.map(dl, range(N)))

    with open(out, "wb") as f:
        for i in range(N):
            part = out + f".part{i}"
            with open(part, "rb") as p:
                f.write(p.read())
            os.remove(part)

    size = os.path.getsize(out)
    dt = time.time() - t0
    print(f"[{name}] 完成: {size/1e9:.2f} GB, 耗时 {dt:.0f}s, 速度 {size/dt/1e6:.1f} MB/s")


if __name__ == "__main__":
    for name, url_name in FILES:
        download_file(name, url_name)
    print("\n全部下载完成 ->", OUT_DIR)
