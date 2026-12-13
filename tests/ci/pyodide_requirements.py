"""印出「網頁版實際用的 Python 套件版本」，給 CI 在一般 CPython 上重現 Pyodide 環境。

來源只有兩個，所以升級 Pyodide 或純 Python 套件時不必再改 workflow：
- webapp/build_bundle.py 的 PYODIDE_RENAMED：Pyodide 發行版裡網頁真的會安裝的 wheel
  （numpy、scipy、pyyaml、uncertainties），檔名帶版本與 cpXY 標籤；
- tests/ci/pyodide-pure.txt：一起打包的純 Python 套件（lmfit、asteval、dill、tmm）。

用法：
    python tests/ci/pyodide_requirements.py            # requirements 格式，一行一個
    python tests/ci/pyodide_requirements.py --python   # Python 版本，例如 3.13
    python tests/ci/pyodide_requirements.py --pyodide  # Pyodide 版本，例如 0.29.5

只用標準函式庫、不 import build_bundle（避免執行它的頂層程式碼），用 ast 讀常數。
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'webapp' / 'build_bundle.py'
PURE = Path(__file__).resolve().parent / 'pyodide-pure.txt'


def _consts() -> dict:
    tree = ast.parse(BUILD.read_text(encoding='utf-8'))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def wheels() -> list[tuple[str, str, str]]:
    """[(套件, 版本, python 標籤)]，只取 .whl（略過 python_stdlib.zip）"""
    res = []
    for name in _consts()['PYODIDE_RENAMED']:
        if not name.endswith('.whl'):
            continue
        pkg, ver, pytag = name.split('-')[:3]
        res.append((pkg, ver, pytag))
    return res


def python_version() -> str:
    tags = {t for _, _, t in wheels() if re.fullmatch(r'cp\d+', t)}
    assert len(tags) == 1, f'PYODIDE_RENAMED 的 cpXY 標籤不一致：{tags}'
    digits = tags.pop()[2:]
    return f'{digits[0]}.{digits[1:]}'


def pyodide_version() -> str:
    m = re.search(r'/v(\d+\.\d+\.\d+)/', _consts()['PYODIDE_CDN'])
    assert m, 'PYODIDE_CDN 看不出 Pyodide 版本'
    return m.group(1)


def pure_pins() -> list[str]:
    return [l.strip() for l in PURE.read_text(encoding='utf-8').splitlines()
            if l.strip() and not l.lstrip().startswith('#')]


def requirements() -> list[str]:
    return [f'{pkg}=={ver}' for pkg, ver, _ in wheels()] + pure_pins()


if __name__ == '__main__':
    arg = sys.argv[1] if len(sys.argv) > 1 else ''
    if arg == '--python':
        print(python_version())
    elif arg == '--pyodide':
        print(pyodide_version())
    else:
        print('\n'.join(requirements()))
