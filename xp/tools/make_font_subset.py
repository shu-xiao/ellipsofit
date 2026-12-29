"""產生 XP 測試版內嵌的中文字型子集

來源：Noto Sans CJK TC Regular（SIL Open Font License 1.1；Ubuntu 套件 fonts-noto-cjk 的 TTC 第 3 個字型）。
保留的字：ASCII、Latin-1、希臘字母、常用標點與符號、上下標、箭頭、數學符號、注音、
全形字元，以及 Big5（cp950）編得出來的所有漢字（約 1.3 萬字），所以檔名、路徑裡的繁體字也顯示得出來。

用法：python make_font_subset.py <NotoSansCJK-Regular.ttc> <輸出 .otf>
"""
import hashlib
import sys

from fontTools import subset
from fontTools.ttLib import TTCollection

TC_INDEX = 3
RANGES = [
    (0x0020, 0x007E), (0x00A0, 0x00FF),          # ASCII、Latin-1（° µ Å ± ×）
    (0x0370, 0x03FF),                            # 希臘字母（Ψ Δ λ ε）
    (0x2000, 0x206F), (0x2070, 0x209F),          # 標點、上下標（Noto Sans CJK 沒有 ₁ ₂ ⁻ 這類上下標數字，介面要寫 ε1、cm-1）
    (0x2100, 0x214F), (0x2190, 0x21FF), (0x2200, 0x22FF), (0x2460, 0x24FF),
    (0x25A0, 0x25FF),                            # 幾何圖形（● ▲）
    (0x3000, 0x303F), (0x3100, 0x312F),          # CJK 標點、注音
    (0xFF00, 0xFFEF),                            # 全形
]


def codepoints():
    cps = set()
    for a, b in RANGES:
        cps.update(range(a, b + 1))
    for cp in range(0x3400, 0xA000):
        try:
            chr(cp).encode('cp950')
        except UnicodeEncodeError:
            continue
        cps.add(cp)
    return cps


def main(src, dst):
    font = TTCollection(src).fonts[TC_INDEX]
    name = font['name'].getDebugName(4)
    if name != 'Noto Sans CJK TC':
        raise SystemExit(f'TTC 第 {TC_INDEX} 個字型是「{name}」，不是 Noto Sans CJK TC')
    cmap = font.getBestCmap()
    keep = sorted(cp for cp in codepoints() if cp in cmap)
    opts = subset.Options()
    opts.layout_features = []          # ImGui（stb_truetype）不用 OpenType 排版功能
    opts.name_IDs = ['*']              # 保留授權、版權字串
    opts.notdef_outline = True
    opts.hinting = False
    opts.desubroutinize = True         # stb_truetype 也能讀 subr，但展開後比較保險
    sub = subset.Subsetter(opts)
    sub.populate(unicodes=keep)
    sub.subset(font)
    font.save(dst)
    data = open(dst, 'rb').read()
    print(f'{name} {font["head"].fontRevision:.3f}: {len(keep)} 字 → {dst} '
          f'{len(data) / 1e6:.2f} MB sha256 {hashlib.sha256(data).hexdigest()[:16]}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
