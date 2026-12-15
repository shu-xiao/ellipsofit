"""Regression tests for Code Review Batch 2 (WebApp / Worker / Desktop async & concurrency fixes)."""
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webapp"))

import desktop  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEBAPP = ROOT / "webapp"


def test_desktop_concurrent_write_db_thread_safe(tmp_path):
    """多執行緒同時寫入 records.json 不會損毀檔案、不拋例外、不殘留 .tmp 檔"""
    app = desktop.App(tmp_path)
    errors = []

    def writer(tid):
        try:
            for i in range(15):
                app.write_db({"fits": {f"t{tid}_{i}": {"mse": i}}, "presets": {}})
                db = app.read_db()
                assert isinstance(db.get("fits"), dict)
                assert isinstance(db.get("presets"), dict)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent DB errors: {errors}"
    leftovers = list(tmp_path.glob("*.tmp"))
    assert not leftovers, f"Leftover temp files: {leftovers}"
    final_db = app.read_db()
    assert isinstance(final_db["fits"], dict) and len(final_db["fits"]) == 1


def test_desktop_backend_send_after_stop_returns_false():
    """Backend.stop() 後呼叫 send() 應安全回傳 False，不拋 OSError/ValueError"""
    b = desktop.Backend(gen=1)
    try:
        b.stop()
        assert b.closed is True
        assert b.send({"id": 1, "cmd": "materials", "args": []}) is False
    finally:
        b.stop()


def test_desktop_adapter_serializes_messages_and_db_writes():
    """EFLocalWorker.postMessage 與 EF_STORE.write 必須串行排隊"""
    assert "this._tx = this._tx.then(" in desktop.ADAPTER
    assert "writeQ = writeQ.then(" in desktop.ADAPTER
    assert "if (!this.alive || this.gen == null) return;" in desktop.ADAPTER


def test_worker_js_caches_api_proxy_and_checks_pylib_ok():
    """worker.js 應在 init() 快取 webapi proxy（不在 onmessage 每次 get），並檢查 pylib.json HTTP 狀態"""
    src = (WEBAPP / "worker.js").read_text(encoding="utf-8")
    assert src.count("py.globals.get('webapi')") == 1
    idx_onmessage = src.index("self.onmessage")
    assert "py.globals.get('webapi')" not in src[idx_onmessage:]
    assert "if (!r.ok) throw new Error('下載 pylib.json 失敗" in src


def test_index_html_async_guards():
    """index.html 關鍵非同步與取消競態防護檢查"""
    html = (WEBAPP / "index.html").read_text(encoding="utf-8")
    # #btnStop 必須拒絕 pyWaitRej 並推進 runGen
    assert "if (pyWaitRej) { pyWaitRej({error:'已停止'}); pyWaitRes = pyWaitRej = null; }" in html
    assert "autoGen++; runGen++;" in html
    # afterReady 必須以 worker !== w 防護
    assert "async function afterReady(w)" in html
    assert "if (worker !== w) return;" in html
    # computeEnz 必須有世代防護
    assert "let enzGen = 0;" in html
    assert "if (myEnz !== enzGen) return;" in html
    # autoQ / autoB / run / runQuickAltFits / runQuickExtra 必須在 finally 檢查世代後再清理 busy 與進度狀態
    assert "finally { if (myGen === autoGen) { busy = false; setButtons(); } }" in html
    assert "if (myRun === runGen) { busy = false; setButtons(); }" in html
    for fn in ("async function runQuickAltFits(", "async function runQuickExtra("):
        start = html.index(fn)
        block = html[start:start + 3500]
        assert "if (myGen === autoGen) { progLabel = 'Auto fit'; progEl = null; busy = false; setButtons(); }" in block
