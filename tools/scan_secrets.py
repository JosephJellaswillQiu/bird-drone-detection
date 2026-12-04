# -*- coding: utf-8 -*-
"""扫描仓库工作区与 git 历史里的敏感信息。

    .venv/bin/python tools/scan_secrets.py
    .venv/bin/python tools/scan_secrets.py --history   # 额外扫全部提交

只报告，不修改任何文件。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (标签, 正则, 说明)
PATTERNS = [
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "私钥内容"),
    ("GH_TOKEN", re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), "GitHub token"),
    ("OPENAI_KEY", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"), "OpenAI 风格密钥"),
    ("AWS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AWS Access Key"),
    ("ASSIGN_SECRET", re.compile(
        r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|"
        r"private[_-]?key)\b\s*[:=]\s*['\"]?[^\s'\"#]{4,}"), "疑似硬编码口令/密钥"),
    ("INTERNAL_IP", re.compile(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b"),
     "内网 IP"),
    # 不再内置具体主机名/账号：换了机器就失效，而且会把仓库里的占位符当成命中。
    # 需要时用 --terms "hostname,account" 临时补充。
    ("WIN_PATH", re.compile(r"[A-Za-z]:\\\\?[A-Za-z0-9_.\\ -]{3,}"), "本机绝对路径"),
    ("HOME_PATH", re.compile(r"/home/(?!student/)[a-z][a-z0-9_-]+/"), "服务器家目录路径（已匿名化的 student 除外）"),
]

SKIP_SUFFIX = {".png", ".jpg", ".jpeg", ".webp", ".pt", ".onnx", ".zip", ".gitignore_global"}


def scan_text(text: str, where: str, hits: list):
    for i, line in enumerate(text.splitlines(), 1):
        if len(line) > 600:
            line = line[:600]
        for tag, rx, desc in PATTERNS:
            for m in rx.finditer(line):
                hits.append((tag, desc, where, i, line.strip()[:150]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", action="store_true", help="同时扫描全部提交内容")
    args = ap.parse_args(argv)

    hits = []
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    print(f"跟踪文件 {len(files)} 个\n")

    for rel in files:
        p = ROOT / rel
        if not p.exists() or p.suffix.lower() in SKIP_SUFFIX:
            continue
        try:
            scan_text(p.read_text(encoding="utf-8", errors="replace"), rel, hits)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 读取失败 {rel}: {e}")

    if args.history:
        r = subprocess.run(["git", "log", "-p", "--all", "--no-color"], cwd=ROOT,
                           capture_output=True, text=True, errors="replace")
        scan_text(r.stdout, "<git history>", hits)

    if not hits:
        print("未发现敏感信息。")
        return 0

    by_tag: dict[str, list] = {}
    for h in hits:
        by_tag.setdefault(h[0], []).append(h)

    print(f"发现 {len(hits)} 处，按类型汇总：\n")
    for tag, items in sorted(by_tag.items(), key=lambda kv: -len(kv[1])):
        print(f"== {tag}（{items[0][1]}）共 {len(items)} 处")
        shown = set()
        for t, desc, where, ln, line in items:
            key = (where, ln)
            if key in shown:
                continue
            shown.add(key)
            print(f"   {where}:{ln}  {line}")
            if len(shown) >= 12:
                print(f"   ... 其余 {len(items) - 12} 处略")
                break
        print()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
