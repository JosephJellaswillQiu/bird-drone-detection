# -*- coding: utf-8 -*-
"""matplotlib 中文字体设置。

服务器上装了 Droid Sans Fallback / 文鼎系列，但 matplotlib 默认只认 DejaVu Sans，
图里的中文会变成方块。这里按优先级挑一个可用的中文字体设进去。
"""

from __future__ import annotations

CANDIDATES = (
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "WenQuanYi Micro Hei",
    "AR PL SungtiL GB",
    "AR PL KaitiM GB",
    "Droid Sans Fallback",
    "AR PL SungtiL GB",
    "AR PL KaitiM GB",
    "SimHei",
    "Microsoft YaHei",
    "PingFang SC",
)

_APPLIED = None


def setup_cjk(verbose: bool = True) -> str | None:
    """把 matplotlib 的默认字体换成可用的中文字体，返回选中的字体名。"""
    global _APPLIED
    if _APPLIED is not None:
        return _APPLIED or None

    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import font_manager, rcParams
    except Exception as e:  # noqa: BLE001
        if verbose:
            print(f"[font] matplotlib 不可用：{e}")
        _APPLIED = ""
        return None

    # fontManager 里可能只有 family name，逐个比对
    available = {f.name for f in font_manager.fontManager.ttflist}
    picked = next((c for c in CANDIDATES if c in available), None)

    if picked is None:
        # 再退一步：直接扫系统字体文件
        import subprocess
        try:
            out = subprocess.run(["fc-list", ":lang=zh", "family"],
                                 capture_output=True, text=True, timeout=10).stdout
            for line in out.splitlines():
                name = line.split(",")[0].strip()
                if name and name in available:
                    picked = name
                    break
        except Exception:  # noqa: BLE001
            pass

    if picked:
        # 注意顺序：西文字体在前、中文字体在后。
        # Droid Sans Fallback 这类字体往往缺 ASCII（连 "/" 都没有），
        # 放第一位会让轴标签里的数字和斜杠变成方块。matplotlib >= 3.6 支持逐字回退，
        # 所以这样排：拉丁字形取 DejaVu，缺的中文字形回退到 picked。
        rcParams["font.sans-serif"] = [picked] + list(rcParams["font.sans-serif"])
        rcParams["axes.unicode_minus"] = False   # 负号也会因为字体缺字变方块
        _APPLIED = picked
        if verbose:
            print(f"[font] 中文字体回退到 {picked}（西文仍用 DejaVu Sans）")
        return picked

    _APPLIED = ""
    if verbose:
        print("[font] 没找到中文字体，图里中文会显示为方块；改用英文标签或装字体")
    return None
