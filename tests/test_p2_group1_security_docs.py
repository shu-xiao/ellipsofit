"""審查 P2 第 1 組（17–20）回歸測試：上傳材料撞名、API 金鑰不放網址、Pyodide 完整性檢查、授權檔、文件與程式一致"""
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / 'webapp'
for _p in (str(ROOT), str(WEB)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

needs_node = pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')


def _node(script: str) -> str:
    r = subprocess.run(['node', '-e', script], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


# ---- 17：上傳材料不可取代內建材料 ----

def _csv(tmp_path, n=1.5):
    p = tmp_path / 'm.csv'
    p.write_text(f'wavelength_nm,n,k\n400,{n},0\n800,{n},0\n', encoding='utf-8')
    return str(p)


@pytest.mark.parametrize('name', ['Si', 'si', 'air', 'Au_JC', 'sapphire', 'Sapphire_uniaxial'])
def test_register_material_rejects_builtin_names(tmp_path, name):
    import webapi
    from ellipsometry.core.dispersion import MaterialLibrary
    before = MaterialLibrary.get('Si').n_k([600.0])[0][0]
    with pytest.raises(ValueError, match='內建材料'):
        webapi.register_material(name, _csv(tmp_path, n=9.9))
    # 內建 Si 沒被改掉
    assert MaterialLibrary.get('Si').n_k([600.0])[0][0] == before


def test_register_material_accepts_new_name_and_lists_it(tmp_path):
    import webapi
    from ellipsometry.core.dispersion import MaterialLibrary
    out = json.loads(webapi.register_material('my_film_p2g1', _csv(tmp_path, n=2.2)))
    assert out['name'] == 'my_film_p2g1'
    assert 'my_film_p2g1' in MaterialLibrary.list_available()
    assert abs(MaterialLibrary.get('my_film_p2g1').n_k([600.0])[0][0] - 2.2) < 1e-12
    # 上傳過的名稱可以再上傳（取代自己上傳的版本），不會被當成內建
    webapi.register_material('my_film_p2g1', _csv(tmp_path, n=2.3))
    assert abs(MaterialLibrary.get('my_film_p2g1').n_k([600.0])[0][0] - 2.3) < 1e-12


def _js_block(src: str, start: str, end: str) -> str:
    i = src.index(start)
    j = src.index(end, i)
    return src[i:j]


@needs_node
def test_web_renames_colliding_upload_stem():
    html = (WEB / 'index.html').read_text(encoding='utf-8')
    block = _js_block(html, 'const builtinMatNames', '\nlet uploaded')
    script = 'let uploaded = {mats: []};\n' + block + r"""
noteBuiltinMats(['air', 'Si', 'Au_JC']);
const out = [safeMatStem('Si'), safeMatStem('si'), safeMatStem('Air'), safeMatStem('NbTiN')];
builtinMatNames.add('si_user');
out.push(safeMatStem('Si'));
uploaded.mats.push({stem: 'Cu'});
noteBuiltinMats(['Cu']);           // Python 回報的清單含使用者上傳的 Cu：不當成內建
out.push(safeMatStem('Cu'));
console.log(JSON.stringify(out));
"""
    assert json.loads(_node(script)) == ['Si_user', 'si_user', 'Air_user', 'NbTiN', 'Si_user2', 'Cu']


# ---- 18：API 金鑰不放網址；Pyodide 套件開著完整性檢查 ----

def test_no_api_key_in_any_request_url():
    html = (WEB / 'index.html').read_text(encoding='utf-8')
    urls = re.findall(r"https://[^\s'\"`]+", html)
    assert not [u for u in urls if re.search(r'[?&](key|api_key|apikey)=', u, re.I)]
    gem = _js_block(html, "if (cfg.provider === 'gemini')", 'return parseAiJsonText')
    assert "'x-goog-api-key': cfg.key" in gem


@needs_node
def test_worker_sri_check_accepts_match_and_rejects_mismatch():
    js = (WEB / 'worker.js').read_text(encoding='utf-8')
    block = _js_block(js, 'async function checkSri', '\nself.fetch')
    script = block + r"""
(async () => {
  const buf = new TextEncoder().encode('ellipsofit wheel bytes');
  const crypto = require('crypto');
  const good = 'sha256-' + crypto.createHash('sha256').update(Buffer.from(buf)).digest('base64');
  await checkSri(buf, good, 'a.whl');
  let rejected = false;
  try { await checkSri(new TextEncoder().encode('tampered'), good, 'a.whl'); } catch (e) { rejected = /SHA-256/.test(e.message); }
  await checkSri(buf, undefined, 'a.whl');   // 沒給 integrity 時不檢查
  console.log(JSON.stringify({rejected}));
})().catch((e) => { console.error(e); process.exit(1); });
"""
    assert json.loads(_node(script)) == {'rejected': True}
    code = '\n'.join(l for l in js.splitlines() if not l.lstrip().startswith('//'))
    assert 'checkIntegrity: false' not in code


def test_build_bundle_updates_lock_sha256_after_slimming(tmp_path):
    import build_bundle
    whl_name = 'scipy-1.14.1-cp313-cp313-pyemscripten_2025_0_wasm32.whl'
    whl = tmp_path / (whl_name + '.wasm')
    with zipfile.ZipFile(whl, 'w') as z:
        z.writestr('scipy/__init__.py', 'x = 1\n')
        z.writestr('scipy/io/__init__.py', '')
        z.writestr('scipy/optimize/tests/test_a.py', '')
        z.writestr('scipy-1.14.1.dist-info/RECORD', 'scipy/__init__.py,,\nscipy/io/__init__.py,,\n')
    lock = tmp_path / 'pyodide-lock.json'
    lock.write_text(json.dumps({'packages': {'scipy': {'file_name': whl_name, 'sha256': '0' * 64},
                                             'numpy': {'file_name': 'numpy.whl', 'sha256': '1' * 64}}}))
    build_bundle.slim_scipy(whl)
    build_bundle.update_lock_sha256(lock, whl_name, whl)
    pk = json.loads(lock.read_text(encoding='utf-8'))['packages']
    assert pk['scipy']['sha256'] == hashlib.sha256(whl.read_bytes()).hexdigest()
    assert pk['numpy']['sha256'] == '1' * 64
    with zipfile.ZipFile(whl) as z:
        assert not any(n.startswith('scipy/io/') or '/tests/' in n for n in z.namelist())


# ---- 19：Win7 本地建置先放授權檔再壓縮；第三方聲明列出 Pyodide ----

def test_win7_build_copies_license_before_zipping():
    ps = (ROOT / 'build_win7_portable.ps1').read_text(encoding='utf-8')
    i_copy = ps.index('foreach ($f in @("LICENSE", "THIRD_PARTY_NOTICES.txt"))')
    i_zip = ps.index('Compress-Archive')
    assert i_copy < i_zip
    assert ps.count('THIRD_PARTY_NOTICES.txt') == 1


def test_third_party_notices_lists_bundled_components():
    t = (ROOT / 'THIRD_PARTY_NOTICES.txt').read_text(encoding='utf-8')
    assert re.search(r'Pyodide[\s\S]{0,300}MPL-2\.0', t)
    for pkg in [p.strip() for p in (ROOT / 'tests' / 'ci' / 'pyodide-pure.txt').read_text(encoding='utf-8').splitlines()
                if p.strip() and not p.startswith('#')]:
        name = re.split(r'[=<>\[ ]', pkg)[0]
        assert name.lower() in t.lower(), f'THIRD_PARTY_NOTICES 漏列網頁版打包的 {name}'


# ---- 20：文件與程式一致 ----

def test_ai_guide_webapi_functions_exist_with_documented_args():
    import inspect
    import webapi
    guide = (ROOT / 'docs' / 'AI_GUIDE.md').read_text(encoding='utf-8')
    sec = guide.split('網頁／桌面版橋接 API')[1].split('\n---')[0]
    calls = re.findall(r'`(\w+)\(([^`]*)\)`', sec)
    assert len(calls) >= 15
    for name, args in calls:
        fn = getattr(webapi, name, None)
        assert callable(fn), f'AI_GUIDE 列出不存在的 webapi.{name}'
        documented = [a.split('=')[0].strip() for a in args.split(',') if a.strip()]
        assert documented == list(inspect.signature(fn).parameters), f'{name} 簽名和文件不符'
    for kind in re.findall(r'`(\w+)`（', sec.split('advanced(')[1]):
        assert f"kind == '{kind}'" in inspect.getsource(webapi.advanced)


def test_version_numbers_agree():
    import ellipsometry
    py = re.search(r'^version = "([^"]+)"', (ROOT / 'pyproject.toml').read_text(encoding='utf-8'), re.M).group(1)
    iss = re.search(r'#define MyAppVersion\s+"([^"]+)"', (ROOT / 'ellipsofit_win7.iss').read_text(encoding='utf-8')).group(1)
    cff = re.search(r'^version: "([^"]+)"', (ROOT / 'CITATION.cff').read_text(encoding='utf-8'), re.M).group(1)
    web = re.search(r"app_version: '([^']+)'", (WEB / 'index.html').read_text(encoding='utf-8')).group(1)
    assert py == iss == cff == web == ellipsometry.__version__


def test_privacy_statements_mention_ai_photo_exception():
    for p in (ROOT / 'README.md', ROOT / 'README.zh-TW.md', WEB / 'llms.txt'):
        t = p.read_text(encoding='utf-8')
        assert '資料不會上傳到任何伺服器' not in t
        assert ('AI 讀圖' in t or 'AI Image Reader' in t) and 'Gemini' in t and 'OpenAI' in t and 'Anthropic' in t


def test_no_streamlit_leftovers():
    hits = []
    for p in list((ROOT / 'ellipsometry').rglob('*.py')) + list((ROOT / 'webapp').glob('*.*')) + list((ROOT / 'docs').glob('*.md')):
        if 'streamlit' in p.read_text(encoding='utf-8', errors='ignore').lower():
            hits.append(p.name)
    assert not hits
