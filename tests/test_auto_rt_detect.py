"""自動辨識 R（反射 Ψ/Δ）與 T（穿透）檔案、缺 R 提示與 Quick 背景順序測試"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'webapp'


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_classify_data_file_r_t_and_split():
    cases = [
        ('sample.dat', 'r\nVASEmethod[x]\nOriginal[x]\nnm\n400 70 20 100 0.1 0.2\n', 'R'),
        ('sample_t.dat', 't\nRTmethod[PolRT=0]\nOriginal[x]\nnm\npT 400 0 0.25 0.005\n', 'T'),
        ('plain.txt', '400\t0.25\n500\t0.30\n600\t0.35\n', 'T'),
        ('ev_t.dat', 'Energy(eV)\tT(%)\n1.0\t50\n2.0\t40\n3.0\t30\n', 'T'),
        ('wide.dat', 'nm\tPsi_70\tDel_70\n400\t20\t100\n500\t22\t110\n', 'R'),
        ('S1_psi_70.dat', '400\t20\n500\t22\n', 'psi'),
        ('S1_del_70.dat', '400\t100\n500\t110\n', 'delta'),
        # 忘記標 psi/del 的兩欄橢偏檔（S3.3）：不應誤判為 T
        ('S1_70.dat', '400\t20.5\n500\t22.1\n600\t25.0\n', 'R'),
    ]
    script = (
        "const fs = require('fs'); global.self = global;\n"
        f"eval(fs.readFileSync({json.dumps(str(WEB / 'core.js'))}, 'utf8'));\n"
        f"const cases = {json.dumps(cases)};\n"
        "console.log(JSON.stringify(cases.map(([n, t]) => self.EFCore.classifyDataFile(n, t))));\n"
    )
    got = json.loads(subprocess.check_output([shutil.which('node'), '-e', script], text=True, encoding='utf-8'))
    assert got == [c[2] for c in cases]


def test_index_html_auto_rt_and_bg_order_wiring():
    html = (WEB / 'index.html').read_text(encoding='utf-8')
    assert 'EFCore.classifyDataFile(' in html
    assert '目前還缺<b>反射 Ψ/Δ</b>' in html
    assert 'isClearGreen' in html
    # Quick 背景先跑 runQuickExtra 再跑 runQuickAltFits
    idx_extra = html.index('await runQuickExtra(job, opts, best, myGen);')
    idx_alt = html.index('await runQuickAltFits(myGen);')
    assert idx_extra < idx_alt
