# 振盪器公式與參數慣例

ellipsofit 的多振盪器模型（程式內部名稱 GenOsc）採用和 J.A. Woollam WVASE「General Oscillator」相同的公式與參數慣例：同一組 Amp、En、Br、style 輸入兩邊，算出的 ε 一樣。本文列出程式實際使用的公式（`ellipsometry/core/dispersion.py`、`ellipsometry/core/oscillators.py`；網頁的 `webapp/core.js` 與之逐點一致，見 `tests/test_js_core.py`）。

- 光子能量 $E$（eV），$\varepsilon = \varepsilon_1 + i\varepsilon_2$。
- 出處：WVASE 手冊 Vol. 2「Modeling and Fitting」第 8 章（GenOsc），頁碼以手冊的 8-n 表示。
- 和教科書寫法不同的地方，在各節的「注意」標出。

## 整層結構

$$
\varepsilon(E) = \varepsilon_{1,\text{offset}} + \varepsilon_{\text{Pole}\,\#1}(E) + \varepsilon_{\text{Pole}\,\#2}(E) + \sum_i \varepsilon_{\text{osc},i}(E)
$$

## Pole（UV pole = Pole #1，IR pole = Pole #2）

$$
\varepsilon_1^{\text{pole}}(E) = \frac{A}{E_n^2 - E^2}, \qquad E_n = 0:\ \ \varepsilon_1^{\text{pole}} = -\frac{A}{E^2}
$$

| 參數 | 單位 | 意義 |
|--|--|--|
| 位置 $E_n$ | eV | 量測範圍外的吸收位置（UV pole 在高能端；IR pole 固定在 0 eV）|
| 強度 $A$ | eV² | WVASE 的 Pole Mag；`.mat` 檔存的就是這個值 |

- 只貢獻 $\varepsilon_1$，沒有吸收。出處：手冊 8-14（Pole #1 & #2）。
- 換成 Sellmeier 寫法：$A/(E_n^2-E^2) = B\,\lambda^2/(\lambda^2-\lambda_n^2)$，其中 $B = A/E_n^2$（對 $\varepsilon_1(0)$ 的貢獻 $\Delta\varepsilon_1(0)$）、$\lambda_n = hc/E_n$。
- 0 eV 的 IR pole 等於沒有阻尼的 Drude 項，$A = \omega_p^2$。

**存檔版本（2026-12 起）。** 舊版 ellipsofit 的 UV pole 強度存的是 $B = A/E_n^2$（無單位）。現在網頁、Python、存檔一律用 $A$（eV²）：

- 網頁模型 JSON 帶 `"ver": 2`，每個多振盪器層帶 `"pv": 2`。沒有這兩個標記的舊模型（瀏覽器裡存的、貼上的 JSON、雲端擬合紀錄、材料預設）載入時，UV pole 的值和上下限乘 $E_n^2$；IR pole 在 0 eV，$A$ 和舊值相同，不用換。
- config／材料規格：`{"position": 10, "A": 30}` 是新寫法；舊的 `{"position": 10, "magnitude": 0.3}` 仍可讀（$A = \text{magnitude}\cdot E_n^2$），擬合路徑 `poles.uv.magnitude` 也照舊可用。

## Lorentz（Lor.n）

$$
\varepsilon(E) = \frac{a\,B_r\,E_n}{E_n^2 - E^2 - iB_rE}, \qquad a = \varepsilon_2(E_n)\ \text{（峰高）}
$$

style 決定 Amp 怎麼換成峰高 $a$（手冊 8-9、8-10）：

| style | 峰高 $a$ | Amp 單位 | En、Br 單位 | 展開 |
|--|--|--|--|--|
| Lor.0 | Amp | 無 | eV | $\text{Amp}\,B_rE_n/(E_n^2-E^2-iB_rE)$ |
| Lor.1 | Amp/Br | eV | eV | $\text{Amp}\,E_n/(\dots)$ |
| Lor.2（預設）| Amp·En/Br | 無 | eV | $\text{Amp}\,E_n^2/(\dots)$，Amp = $\Delta\varepsilon_1(0)$ |
| Lor.5 / 6 / 7 | 同 .0 / .1 / .2 | 無 / cm⁻¹ / 無 | cm⁻¹ | En、Br 先換成 eV（1 cm⁻¹ = 1.2398×10⁻⁴ eV）|

- Br 是 $\varepsilon_2$ 峰的展寬（約等於 FWHM）。
- **注意：** 教科書常寫成 $f\,\omega_p^2/(\omega_0^2-\omega^2-i\gamma\omega)$；對應關係是 $\gamma = B_r$、$f\omega_p^2 = a\,B_rE_n$。

## Harmonic（Har.n）

$$
\varepsilon(E) = \frac{a\,B_r\,E_n}{E_n^2 - E^2 + B_r^2/4 - iB_rE}
$$

- $a$ 依 style 同 Lorentz 表（Har.0/1/2/5/6/7）。
- **注意：** 分母多了 $+B_r^2/4$，所以 Harmonic 和 Lorentz 不是同一個公式；$B_r$ 小時兩者接近。

## Gaussian（Gau.n）

$$
\varepsilon_2(E) = a\left[e^{-\left(\frac{E-E_n}{\sigma}\right)^2} - e^{-\left(\frac{E+E_n}{\sigma}\right)^2}\right],\qquad \sigma = \frac{B_r}{2\sqrt{\ln 2}}
$$

$$
\varepsilon_1(E) = \frac{2a}{\sqrt{\pi}}\left[D\!\left(\frac{E+E_n}{\sigma}\right) - D\!\left(\frac{E-E_n}{\sigma}\right)\right]\quad(D = \text{Dawson 函數，解析 KK})
$$

- Br = FWHM，$a$ 依 style（預設 Gau.0：Amp = 峰高）。

## Drude（Drd.n，沒有 En）

| style | 公式 | Amp | Br | $\omega_p^2$（eV²）|
|--|--|--|--|--|
| Drd.0 | $-\text{Amp}\,B_r/(E^2 + iB_rE)$ | eV | eV | Amp·Br |
| Drd.1（預設）| $-\text{Amp}/(E^2 + iB_rE)$ | eV² | eV | Amp |
| Drd.5 | 同 Drd.0 | cm⁻¹ | cm⁻¹ | Amp·Br·$k^2$ |
| Drd.6 | 同 Drd.1 | cm⁻² | cm⁻¹ | Amp·$k^2$ |

$k$ = 1 cm⁻¹ 的能量（eV）。出處：手冊 8-20。

- 統一寫法：$\varepsilon(E) = -\omega_p^2/(E^2 + i\Gamma E)$，$\Gamma = B_r$（cm⁻¹ style 乘 $k$）。這就是教科書的 Drude 式（以 eV 表示 $\hbar\omega_p$、$\hbar\Gamma$）。
- 電阻率與散射時間（`drude_rt` 振盪器，或報告模式的換算）：

$$
\rho = \frac{\hbar\,\Gamma}{\varepsilon_0\,\omega_p^2},\qquad \tau = \frac{\hbar}{\Gamma}
$$

- 例（手冊圖 8-22）：Drd.1 Amp = 0.20385 eV²、Br = 0.08227 eV，等於 ρ = 0.003 Ω·cm、τ = 8 fs（`tests/test_param_display.py` 驗證）。
- 舊版 ellipsofit 的 Drude 一律當 Drd.1；現在 style 留空也還是 Drd.1，舊模型結果不變。
- **`.mat` 匯入：** Drude 行（type 6）照 [Genosc-Parser](https://github.com/ivergara/genosc-parser) 讀成「Amp、Br」兩欄，style 在第三個整數欄。這個排法還沒用 WVASE 實際存出的 Drude `.mat` 驗證；若第二欄是 0 而第三欄大於 0，改當成「Amp、En(=0)、Br」。

## 量子修正 Drude（`drude_qc`，無序金屬薄膜）

給 NbN、NbTiN 這類 $k_F l \sim 1$ 的無序薄膜用。出處：Kern et al., *Optical and transport properties of NbN thin films revisited*, arXiv:2405.03704 (2024)，Eq. (1)–(3)：

$$
\operatorname{Re}\sigma(\omega) = \frac{\sigma_0}{1+x^2}\left[1 - Q^2\left(1-\sqrt{\Omega/\Gamma}\right)e^{-x^2/2}\right],\qquad x = \frac{\hbar\omega}{\hbar\Gamma},\qquad \hbar\Omega = \sqrt{(\hbar\omega)^2 + (\pi k_BT)^2}
$$

$\operatorname{Im}\sigma$ 由 Kramers–Kronig 得到。寫成 $\varepsilon$（$E = \hbar\omega$，eV）：

$$
\varepsilon(E) = -\frac{\omega_p^2}{E^2 + i\Gamma E} + \frac{\omega_p^2 Q^2}{\Gamma E}\Big[\mathcal{H}[h](x) - i\,h(x)\Big],\qquad
h(x) = \frac{\left(1-(x^2+t^2)^{1/4}\right)e^{-x^2/2}}{1+x^2},\qquad t = \frac{\pi k_BT}{\hbar\Gamma}
$$

$$
\mathcal{H}[h](x) = \frac{2x}{\pi}\,\mathrm{P}\!\!\int_0^\infty \frac{h(s)}{x^2-s^2}\,ds
$$

| 參數 | 意義 | 單位 |
|--|--|--|
| Amp | $\omega_p^2 = \sigma_0\hbar\Gamma/\varepsilon_0$（同 Drd.1）| eV² |
| Br | $\Gamma$ | eV |
| Q | 量子修正強度，$Q \approx 1/(k_F l)$；$Q = 0$ 就是一般 Drude | — |
| T | 量測溫度（預設 300 K，通常固定不擬合）| K |

- 直流電導率：$\sigma_{DC} = \sigma_0\left[1 - Q^2\left(1-\sqrt{\pi k_BT/\hbar\Gamma}\right)\right]$；$T \to 0$ 時就是論文的 $\sigma_{DC} = \sigma_0(1-Q^2)$。所以光學的 $\rho = 1/\sigma_0$ 比直流電阻率小。報告模式同時列出 $\rho$（光學，$\sigma_0$）和 $\rho_{DC}$（推算）。
- $0 \le Q \le 1$ 時 $\varepsilon_2 \ge 0$（被動）。
- **數值 KK：** 先扣掉 $h(x)$ 去掉主值奇點，$\int_0^{12}[h(s)-h(x)]/(x^2-s^2)\,ds$ 用 $s = u^2$ 換變數、64 段 × 16 點 Gauss–Legendre，再加回解析的 $h(x)\ln|(12+x)/(12-x)|/(2x)$。$s > 12$ 時 $h < 10^{-23}$，可忽略。與 scipy `quad(weight='cauchy')` 相差 < 1e-10（`tests/test_drude_qc.py`）。Python 在 `ellipsometry/core/oscillators.py`，JS 在 `webapp/core.js`，兩邊由 `tests/test_js_core.py` 逐點對照。
- **和 Baránek 2024 的差別：** Baránek et al., arXiv:2408.00623 (2024) 引用同一個模型，但指數和分母寫成 $\Omega$ 而不是 $\omega$。這裡照原始出處 Kern 的 Eq. (3)；300 K、$\Gamma \approx 2$ eV 時 $\pi k_BT \approx 0.08$ eV，兩種寫法只在很低能量有差別。
- Kern 把交叉尺度固定在 $\Gamma/2$（論文的選擇），更無序的樣品可能不同。

**能分辨多少（300–2000 nm 的 Ψ/Δ）：** 用 Kern 的 NbN 參數做合成數據（5–50 nm，Si 或 Si 上 100/300 nm SiO₂，55/65/75°，σΨ = 0.05°、σΔ = 0.1°）：

- 量子修正 Drude 和「一般 Drude + 紫外 Lorentz + 1.2 eV 附近的寬 Lorentz」都能擬合到雜訊內（χ̃ < 1），ε 相差 ≤ 1.8%（最大在 2000 nm）。只靠 Ψ/Δ 分不出這兩種模型。
- 在模型內，Q 與 Γ 的相關係數 −0.8 到 −0.99，與 $\omega_p^2$ 為 −0.7 到 −0.95。
- 一般 Drude + 一個紫外 Lorentz 擬合 Q = 0.75 的數據明顯不好（χ̃ 6–10），Q = 0.45 時 χ̃ 1.4–2。

所以這個波段擬合出的 Q 是**模型內**的數值，不能單獨當作 $k_F l$ 的量測結果。Kern 擬合 300–800 nm，另外用中紅外（1.7–7.2 μm）和直流電阻驗證；Baránek 用 400–1000 nm。

## Tauc-Lorentz

$$
\varepsilon_2(E) = \frac{A\,E_0\,C\,(E-E_g)^2}{\left[(E^2-E_0^2)^2 + C^2E^2\right]E}\quad (E > E_g),\qquad 0\ \ (E \le E_g)
$$

- $\varepsilon_1$：Jellison & Modine (1996) 解析 KK（不含 $\varepsilon_\infty$）。
- 參數 Amp（eV）、En = $E_0$、Br = $C$、Eg，都是 eV。WVASE 內部限制 $E_g < E_0$、$C < 2E_0$（手冊 8-23）。

## Cody-Lorentz

$$
\varepsilon_2(E) = \frac{(E-E_g)^2}{(E-E_g)^2 + E_p^2}\cdot\frac{A\,E_0\,B_r\,E}{(E^2-E_0^2)^2 + B_r^2E^2}\quad (E > E_g + E_t)
$$

- $E \le E_g + E_t$ 時是 Urbach 尾巴 $\frac{E_1}{E}\,e^{(E-E_g-E_t)/E_u}$；$E_t$ 是相對 $E_g$ 的偏移（手冊 8-24）。$\varepsilon_1$ 用數值 KK。

## 其他

| 類型 | 公式 |
|--|--|
| TOLO | $A\,\dfrac{E_{LO}^2 - E^2 - iB_{LO}E}{E_{TO}^2 - E^2 - iB_{TO}E}$，$A$ 依 style 0/1/2（5/6/7 用 cm⁻¹）|
| CPPB | $\Phi e^{i\theta}\left(\dfrac{\Gamma}{2E_g - 2E - i\Gamma}\right)^{\mu}$；$\mu = 0$ 時 $\Phi e^{i\theta}\ln(2E_g-2E-i\Gamma)$ |
| CPM0–3 | Adachi 臨界點模型（手冊 8-41）|
| Tanguy | Wannier 激子（手冊 8-42；Tanguy, PRL 75, 4090 (1995)）|

## 顯示切換：「WVASE」與「報告」

網頁「擬合參數」上方的「數值單位」只改顯示和匯出（參數表、複製結果、CSV、HTML 報告），擬合本身不變。選擇記在瀏覽器裡。

| 模型 | WVASE（和 WVASE 畫面一樣）| 報告 |
|--|--|--|
| 厚度 | nm | nm |
| Pole | Pole #1/#2 Pos（eV）、Mag $A$（eV²）| 位置（eV）、$\Delta\varepsilon_1(0) = A/E_n^2$；0 eV pole → $\omega_p = \sqrt{A}$ |
| Drude | Amp、Br（依 Drd style 的單位）| $\omega_p$（eV）、$\Gamma$（eV）、$\rho$（μΩ·cm）、$\tau$（fs）|
| 量子修正 Drude | Amp（eV²）、Br（eV）、Q、T（K）| $\omega_p$、$\Gamma$、$Q$、$k_Fl \approx 1/Q$、$\rho$（光學）、$\rho_{DC}$（推算）、$\tau$ |
| Lorentz | Amp、En、Br（依 Lor style）| $E_0$、$\gamma$（eV）、$\Delta\varepsilon = a\,B_r/E_n$ |
| Harmonic | Amp、En、Br | $E_0$、$\gamma$、$\Delta\varepsilon = a B_rE_n/(E_n^2 + B_r^2/4)$ |
| Gaussian | Amp、En、Br | 中心、FWHM（eV）、$\varepsilon_2$ 峰值 |
| TOLO、CPPB | Amp、En、Br… | cm⁻¹ style 換成 eV |
| 其他 | 原值 | 原值 |

- 報告模式的誤差（± 90% FOM 和 ± 90% 統計誤差兩欄各自換算）用 Jacobian 和相關矩陣傳遞：$\sigma_q^2 = \sum_{ij} \frac{\partial q}{\partial p_i}\frac{\partial q}{\partial p_j}\sigma_i\sigma_j\rho_{ij}$，偏導數用中央差分（相對步長 10⁻⁶）。只依賴固定參數的量不顯示誤差。統計誤差欄也用同一個相關矩陣（FOM 的 $C$）；它本身來自 sandwich 共變異數，相關係數可能略有不同，所以換算後的統計誤差是近似值。
- Profile 90% 區間只對擬合參數本身算；換算過的量（例如 ρ）留空。相關矩陣維持擬合參數的名稱。
- 程式：`ellipsometry/core/param_display.py`（Python）與 `webapp/core.js` 的 `paramRows`，兩邊由 `tests/test_param_display.py` 對照。

## 參考資料

- J.A. Woollam Co., *Guide to Using WVASE*, Vol. 2, ch. 8 (General Oscillator Layer).
- G.E. Jellison Jr. & F.A. Modine, *Appl. Phys. Lett.* 69, 371 (1996) — Tauc-Lorentz。
- A.S. Ferlauto et al., *J. Appl. Phys.* 92, 2424 (2002) — Cody-Lorentz。
- B. Tanguy, *Phys. Rev. Lett.* 75, 4090 (1995) — Tanguy 激子。
- Kern et al., arXiv:2405.03704 (2024) — 無序 NbN 的量子修正 Drude（`drude_qc`）。
- Baránek et al., arXiv:2408.00623 (2024) — 同一模型用在 PLD NbN 薄膜。
- I. Vergara, Genosc-Parser, https://github.com/ivergara/genosc-parser — `.mat` 振盪器行的欄位順序。
