"""把 Claude Artifact 版的 index.html 轉成獨立網頁（GitHub Pages 與電腦版共用）：

    python webapp/make_standalone.py webapp/dist/index.html site/index.html

- 擬合紀錄、材料預設：Claude 雲端資料庫 → 瀏覽器 localStorage，可匯出 / 匯入 JSON
- 下載：Claude downloads 權限 → 一般瀏覽器下載（.dat）
- 拍照讀數據：獨立版沒有 window.claude，提供本機曲線追蹤與自備 API Key（BYOK）AI 讀圖
- 電腦版（desktop.py）先注入 window.EF_LOCAL / EF_STORE：計算改走本機 Python，紀錄存本機檔案
"""
import sys, re


def transform(h: str) -> str:
    """Artifact 版 index.html（demo 已代入）→ 獨立版（GitHub Pages / 電腦版共用）"""
    def rep(old, new, count=1):
        nonlocal h
        n = h.count(old)
        assert n == count, (old[:80], n)
        h = h.replace(old, new)


    # Claude-only meta
    h = re.sub(r'<meta name="claude:search"[^>]*>\n', '', h)

    # --- records / presets: localStorage instead of the cloud db ---
    rep('<summary>擬合紀錄與材料預設（雲端）</summary>\n  <p class="note" id="dbNote">連線雲端資料庫中…</p>',
        '<summary>擬合紀錄與材料預設（存在這個瀏覽器）</summary>\n  <p class="note" id="dbNote">讀取中…</p>\n'
        '  <div class="row" style="margin-top:4px"><button class="sm" id="dbExport">匯出紀錄（JSON）</button>'
        '<button class="sm" id="dbImport">匯入紀錄（JSON）</button>'
        '<input type="file" id="dbFile" accept=".json,application/json" hidden aria-label="匯入紀錄檔"></div>')

    start = h.index("if (window.claude && claude.use) claude.use('db').then(async (d) => {")
    endtok = "}); else $('dbNote').textContent = '這個環境沒有雲端資料庫。';"
    end = h.index(endtok) + len(endtok)
    LOCAL = r"""// 獨立版：紀錄和預設存在瀏覽器的 localStorage（不會上傳），可匯出 / 匯入 JSON
    const LDB = 'ef_db_v1';
    function ldbPrune(o) {
     if (o && o.fits && typeof o.fits === 'object') {
      const entries = Object.entries(o.fits).sort((a, b) => ((b[1] && b[1].created) || 0) - ((a[1] && a[1].created) || 0));
      if (entries.length > 200) o.fits = Object.fromEntries(entries.slice(0, 200));
     }
     return o;
    }
    function ldbRead() { try { const o = JSON.parse(localStorage.getItem(LDB)); if (o && o.fits && o.presets) return o; } catch(e) {} return {fits: {}, presets: {}}; }
    function ldbWrite(o) { localStorage.setItem(LDB, JSON.stringify(ldbPrune(o))); }
    dbx = {doc: (path) => { const [c, id] = path.split('/'); return {
      set: async (v) => { const o = ldbRead(); o[c][id] = v; ldbWrite(o); },
      delete: async () => { const o = ldbRead(); delete o[c][id]; ldbWrite(o); }}; }};
    function dbNoteText() { $('dbNote').textContent = `目前有 ${records.length} 筆擬合紀錄、${presets.length} 個材料預設，只存在你的電腦，換瀏覽器或清除網站資料就會不見。每次擬合完會自動存一筆，可以匯出備份。`; }
    function dbLoad() {
     const o = ldbRead();
     records = Object.values(o.fits).sort((a, b) => b.created - a.created).slice(0, 200);
     presets = Object.values(o.presets).sort((a, b) => a.name.localeCompare(b.name));
     dbNoteText(); renderDb(); renderLayers();
    }
    setTimeout(() => { try { dbLoad(); } catch(e) { $('dbNote').textContent = '讀取瀏覽器紀錄失敗：' + (e.message || e); } }, 0);
    $('dbExport').onclick = () => {
     const blob = new Blob([JSON.stringify(ldbRead(), null, 1)], {type: 'application/json'});
     saveBlob(blob, `ellipsofit_records_${new Date().toISOString().slice(0, 10)}.json`);
    };
    $('dbImport').onclick = () => $('dbFile').click();
    $('dbFile').onchange = async (e) => {
     const f = e.target.files[0]; e.target.value = ''; if (!f) return;
     try {
      const inc = JSON.parse(await f.text()), o = ldbRead();
      let n = 0;
      const badKeys = new Set(['__proto__', 'constructor', 'prototype']);
      for (const c of ['fits', 'presets']) for (const [id, v] of Object.entries((inc && inc[c]) || {})) {
       if (badKeys.has(id)) continue;
       if (v && typeof v === 'object' && (c === 'presets' ? typeof v.name === 'string' && typeof v.layer === 'string' : typeof v.model === 'string')) {
        const rec = {...v, id};
        if (c === 'fits' && !(typeof rec.created === 'number' && isFinite(rec.created))) rec.created = Date.now();
        o[c][id] = rec; n++;
       }
      }
      ldbWrite(o); dbLoad(); setStatus(`已匯入 ${n} 筆`);
     } catch(err) { setStatus('匯入失敗：' + (err.message || err)); }
    };"""
    h = h[:start] + LOCAL + h[end:]
    rep("records.unshift({id, ...rec}); renderDb(); $('dbNote').textContent = `雲端：${records.length} 筆擬合紀錄、${presets.length} 個材料預設。`; }",
        "records.unshift({id, ...rec}); renderDb(); dbNoteText(); }")
    rep("$('dbNote').textContent = '擬合紀錄沒存到雲端：' + (e.message || e);", "$('dbNote').textContent = '擬合紀錄沒存到瀏覽器（空間可能滿了）：' + (e.message || e);")
    rep("if (!dbx) { setStatus('沒有雲端資料庫，無法存預設'); return; }", "if (!dbx) { setStatus('無法存預設'); return; }")
    rep("// ---------- 雲端：擬合紀錄、材料預設 ----------", "// ---------- 擬合紀錄、材料預設（localStorage）----------")

    # --- downloads: plain Blob download, keep .dat ---
    SAVEBLOB = r"""function saveBlob(blob, name) {
     const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name;
     document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }
    """
    if "// 下載要透過 Claude 的 downloads 權限" in h:   # artifact build (Claude downloads capability)
        start = h.index("// 下載要透過 Claude 的 downloads 權限")
        end = h.index("const genBytes = ")
        h = h[:start] + "// 獨立版：一般瀏覽器下載（報告匯出等用 downloads 判斷能不能下載）\nconst downloads = true;\n" + SAVEBLOB + \
            "async function download(name, text) { const isCsv = /\\.csv$/i.test(name); const mime = isCsv ? 'text/csv;charset=utf-8' : /\\.html?$/i.test(name) ? 'text/html;charset=utf-8' : /\\.json$/i.test(name) ? 'application/json;charset=utf-8' : 'text/plain;charset=utf-8'; const payload = isCsv && !text.startsWith('\\uFEFF') ? '\\uFEFF' + text : text; saveBlob(new Blob([payload], {type: mime}), name); setStatus(`已下載：${name}`); }\n" + h[end:]
        rep("download('generated_R.txt', genOut.R_text)", "download('generated_R.dat', genOut.R_text)")
        rep("download('generated_T.txt', genOut.T_text)", "download('generated_T.dat', genOut.T_text)")
        rep('<p class="note" id="genDlNote" hidden>下載的檔案是橢偏儀 .dat 格式的文字檔，只能存成 .txt；要給其他軟體讀時把副檔名改成 .dat。這個網頁可以直接讀 .txt。</p>', '')
        rep('<button class="sm" id="genDlR" hidden>下載 R（.txt）</button>', '<button class="sm" id="genDlR">下載 R .dat</button>')
        rep('<button class="sm" id="genDlT" hidden>下載 T（.txt）</button>', '<button class="sm" id="genDlT">下載 T .dat</button>')
    else:                                            # webapp/index.html already downloads with a Blob
        rep("function download(name, text) {", SAVEBLOB + "function download(name, text) {")


    # 電腦版：webapp/desktop.py 會先注入 window.EF_LOCAL（本機 Python 後端 + 本機檔案存紀錄）
    rep("worker = new Worker('worker.js');",
        "worker = window.EF_LOCAL ? new EFLocalWorker() : new Worker('worker.js');")
    rep("function ldbRead() { try { const o = JSON.parse(localStorage.getItem(LDB));",
        "function ldbRead() { try { const o = window.EF_STORE ? EF_STORE.read() : JSON.parse(localStorage.getItem(LDB));")
    rep("function ldbWrite(o) { localStorage.setItem(LDB, JSON.stringify(ldbPrune(o))); }",
        "function ldbWrite(o) { ldbPrune(o); if (window.EF_STORE) EF_STORE.write(o); else localStorage.setItem(LDB, JSON.stringify(o)); }")
    rep("只存在你的電腦，換瀏覽器或清除網站資料就會不見。",
        "${window.EF_STORE ? '存在電腦的 ' + EF_STORE.path + '。' : '只存在這個瀏覽器，換瀏覽器或清除網站資料就會不見。'}")
    rep("<summary>擬合紀錄與材料預設（存在這個瀏覽器）</summary>", "<summary>擬合紀錄與材料預設</summary>")

    assert 'window.claude' in h  # photo import stays guarded and hidden
    assert "claude.use('db')" not in h and "claude.use('downloads')" not in h
    return h


if __name__ == '__main__':
    from pathlib import Path
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    out = transform(src.read_text(encoding='utf-8'))
    dst.write_text(out, encoding='utf-8')
    print('ok', len(out))
