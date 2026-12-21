# ellipsofit：給 Claude 的工作說明

- 專案概觀與 Python API：`README.md`、`docs/AI_GUIDE.md`。網頁版架構：`webapp/README.md`。
- **重建 / 更新 Claude Artifact 網頁版**：照 `docs/CLAUDE_ARTIFACT.md`。重點：
  - `bash scripts/build_claude_artifact.sh` 產生 `webapp/dist/` 與 `MANIFEST.json`。
  - Pyodide 必須自帶在 Artifact 裡（CSP 擋 CDN fetch），不要改成從 CDN 載入。
  - 更新既有成品時只發佈 sha256 有變的檔案；成品若含 `.mat` 基板檔，先用 `scripts/extract_mats_from_pylib.py` 取出再重建。
- **真實量測資料不進這個公開 repo**；測試與 CI 只用 `webapp/demo_R.dat` / `demo_T.dat` 這類公開範例或合成資料。
- 測試：`bash tests/ci/run_suite.sh`（CI 同一支）。JS 核心有 `tests/test_js_core.py` 逐點比對 Python。
