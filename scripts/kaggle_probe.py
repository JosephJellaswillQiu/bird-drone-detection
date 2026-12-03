#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""判断 Kaggle 数据集能否匿名下载：看下载端点是返回 zip 还是重定向到登录页。

    .venv/bin/python scripts/kaggle_probe.py stealthknight/bird-vs-drone

只发 HEAD 类请求，不真的下整包。
"""

import sys
import urllib.error
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/120"}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main(ref):
    url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}"
    print(f"URL {url}\n")

    # 1) 不跟随重定向，看它把我们要去哪儿
    op = urllib.request.build_opener(NoRedirect)
    try:
        r = op.open(urllib.request.Request(url, headers=UA, method="GET"), timeout=25)
        print(f"  直连: status={r.status} type={r.headers.get('Content-Type')} "
              f"len={r.headers.get('Content-Length')}")
        blen = int(r.headers.get("Content-Length") or 0)
        head = r.read(4)
        print(f"  前 4 字节: {head!r}   （PK\\x03\\x04 表示是真 zip）")
        if blen > 0:
            print(f"  可匿名下载，大小 {blen/2**20:.0f} MB")
    except urllib.error.HTTPError as e:
        loc = e.headers.get("Location", "")
        print(f"  直连: HTTP {e.code}  Location={loc[:120]}")
        print(f"  -> {'需要登录（重定向到 accounts/login）' if 'login' in loc else '被拒绝'}")
    except Exception as e:  # noqa: BLE001
        print(f"  直连失败: {type(e).__name__}: {e}")

    # 2) 跟随重定向，看最终拿到的是什么
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25)
        body = r.read(2000)
        print(f"  跟随重定向后: status={r.status} type={r.headers.get('Content-Type')}")
        print(f"  内容开头: {body[:120]!r}")
    except urllib.error.HTTPError as e:
        print(f"  跟随重定向后: HTTP {e.code}")
    except Exception as e:  # noqa: BLE001
        print(f"  跟随重定向失败: {type(e).__name__}: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    main(sys.argv[1])
