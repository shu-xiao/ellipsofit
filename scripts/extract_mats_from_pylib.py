"""從一份已發佈的 pylib.json 取出 .mat 基板檔，重建時用 EF_MAT_DIR 放回去。

公開 repo 不放 .mat（可能是授權不明或私人量測得到的材料檔）。已經有一份含 .mat 的成品時，
重建前先把舊的 pylib.json 下載下來，用這支取出，再：

    python scripts/extract_mats_from_pylib.py old_pylib.json /tmp/mats
    EF_MAT_DIR=/tmp/mats bash scripts/build_claude_artifact.sh

/tmp/mats 放在 repo 外面，不要 commit。
"""
import json
import sys
from pathlib import Path


def main(src: str, out_dir: str) -> int:
    files = json.loads(Path(src).read_text(encoding='utf-8'))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for key, text in files.items():
        if key.endswith('.mat'):
            (out / Path(key).name).write_text(text, encoding='utf-8')
            n += 1
    print(f'{n} .mat files → {out}')
    return 0 if n else 1


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
