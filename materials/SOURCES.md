# 材料資料來源

所有資料來自 [refractiveindex.info](https://refractiveindex.info/) GitHub database。

命名規則（不同作者分開存）：
- `{material}.csv` — 主要版本（現代寬頻量測，預設用這個）
- `{material}_JC.csv` — Johnson & Christy 1972（noble metals 經典，僅 Au）
- `{material}_Palik.csv` — Palik Handbook 章節作者原始資料

> **CRC Handbook** 只有少數固定波長的折射率，不適合擬合，未收錄。
> **J&C 1972** (Phys. Rev. B 6, 4370) 只有 Cu, Ag, Au 三個 noble metals。

## Si

### 主要：Franta-25C
- Franta et al. 2017 (25°C), Crystals 7, 277
- 文件覆蓋：31-309000 nm
- 實際下載：4001 點，31–309963 nm

### Palik：Aspnes
- Aspnes & Studna 1983, Phys. Rev. B 27, 985 (Palik)
- 文件覆蓋：207-840 nm
- 實際下載：46 點，207–827 nm

## SiO2

### 主要：Malitson
- Malitson 1965, J. Opt. Soc. Am. 55, 1205 (in Palik)
- 文件覆蓋：210-6700 nm (公式)
- 實際下載：6491 點，210–6700 nm

## Al2O3

### 主要：Boidin
- Boidin et al. 2016, Thin Solid Films 615, 11
- 文件覆蓋：250-2500 nm
- 實際下載：424 點，300–18003 nm
- 已截斷為 300–2500 nm（來源有效範圍 250–2500 nm）：原檔 2500 nm 以外是外插（k 全為 0、
  10.6 µm 附近 n 掉到 0.58，違反 KK），不是量測值，已刪除。若重新執行 download_materials.py
  需再截斷一次。

### Palik：Querry-o
- Querry 1985, Optical constants (CRDEC-CR-85034)，單晶藍寶石 o 光（refractiveindex.info `Al2O3/nk/Querry-o.yml`）
- 文件覆蓋：210 nm-55 um
- 實際下載：612 點，210–55556 nm
- ⚠️ 可見光 k≈0.02（實際藍寶石 k≈0，等於 1 mm 基板完全不透光），n 比 Malitson 低約 0.015；
  只適合紅外。可見光／近紅外的藍寶石基板請用 `sapphire`（= `Sapphire_o_Sellmeier`，Malitson）。
- 資料修正：原檔有 11 列 k < 0（210–280 nm 共 8 列、27.8–29.4 µm 共 3 列；非物理，
  為來源表內的負值），已一律夾成 k = 0，n 不變。
- 舊版 `Al2O3_Palik.csv` 經查是**金屬鋁**的 Querry 資料（@500 nm n=0.668、k=5.168），
  當年 `Al2O3/nk/Querry.yml` 路徑取回錯檔，已以本筆取代。

## TiO2

### 主要：Sarkar
- Sarkar et al. 2019, ACS Appl. Mater. Interfaces 11, 13752–13760
- 文件覆蓋：300-2000 nm
- 實際下載：977 點，300–1690 nm

### Palik：Devore-o
- DeVore 1951 (Palik Handbook ch., ordinary ray)
- 文件覆蓋：430-1530 nm
- 實際下載：1101 點，430–1530 nm

## Au

### 主要：McPeak
- McPeak et al. 2015, ACS Photonics 2, 326 (template-stripped film)
- 文件覆蓋：300-1700 nm
- 實際下載：141 點，300–1700 nm

### J&C：Johnson
- Johnson & Christy 1972, Phys. Rev. B 6, 4370
- 文件覆蓋：188-1937 nm
- 實際下載：49 點，188–1937 nm

### Hagemann：Hagemann（`Au_Hagemann.csv`，舊名 `Au_Palik.csv`）
- Hagemann, Gudat & Kunz 1975, J. Opt. Soc. Am. 65, 742
- 文件覆蓋：1.24nm-249um
- 實際下載：149 點，0–248000 nm
- ⚠️ 不是 Palik 手冊的金表。可見光點很稀疏（620→827→1240 nm），@633 nm n=0.48，
  J&C 0.18、Olmon 0.17、McPeak 0.14，約高 3 倍；可見光請用 `Au`（McPeak）或 `Au_JC`。

## Al

### 主要：Rakic
- Rakić 1995, Appl. Opt. 34, 4755 (Brendel-Bormann)
- 文件覆蓋：125 nm-200 um
- 實際下載：206 點，0–200000 nm

### Palik：Hagemann
- Hagemann et al. 1975 (Palik Handbook ch.)
- 文件覆蓋：1.24nm-249um
- 實際下載：148 點，0–1240000 nm

## MgO

### 主要：Synowicki
- Synowicki & Tiwald 2004, Thin Solid Films 455, 248
- 文件覆蓋：130 nm-33 um
- 實際下載：400 點，130–33000 nm

### Palik：Stephens
- Stephens & Malitson 1952 (Palik Handbook ch.)
- 文件覆蓋：360-5400 nm (公式)
- 實際下載：5041 點，360–5400 nm


## 別名

- **sapphire** → 等同 `Sapphire_o_Sellmeier`（單晶藍寶石尋常光 $n_o$，Malitson 1962；各向同性近似，未含 $n_e$ 單軸雙折射；若需非晶薄膜氧化鋁請直接指定 `Al2O3`）

## 複合基板（不是單一材料，需用膜層堆疊定義）

### SiO2/Si （熱氧化片）
Si wafer 上長一層熱氧化 SiO2，常見厚度 100/200/285/300/500 nm。
在 config 內定義為兩層：
```yaml
layers:
  - { name: SiO2_thermal, material: SiO2, thickness: 285,      fit_thickness: false }
  - { name: substrate,    material: Si,   thickness: infinite }
```
## 玻璃與石英（來源：refractiveindex.info database，CC0）
從 polyanskiy/refractiveindex.info-database 的 YAML 轉成 5 nm 間隔的表格。
- **Glass_BK7**：SCHOTT N-BK7，Sellmeier（formula 2）加 SCHOTT 2017 Zemax 目錄的 k 表，300–2500 nm。
- **Glass_SodaLime**：鈉鈣玻璃（一般窗玻璃／載玻片），M. Rubin, Solar Energy Materials 12, 275 (1985)，
  "clear" 樣品，Cauchy 式 n 加量測 k，310–2500 nm。
- **Quartz_o**：晶體石英 o 光，G. Ghosh, Opt. Commun. 163, 95 (1999)，250–2050 nm，k = 0。
熔融石英（非晶）請用 `SiO2`（Malitson）。

## Sapphire_o_Sellmeier / Sapphire_e_Sellmeier
- 藍寶石（c 軸）o 光 / e 光，Malitson 1962 Sellmeier 公式（J. Opt. Soc. Am. 52, 1377；
  e 光係數見 Malitson & Dodge 1972），150–5000 nm，k = 0。公開文獻公式，非 WVASE 檔。

## WVASE .mat 名稱的對應（refractiveindex.info 取代）
repo 不附 WVASE 的 .mat 檔。若 `MaterialLibrary.get()` 找不到同名 CSV 也找不到本機 .mat，會改用下表最接近的
refractiveindex.info 資料（`MaterialLibrary.MAT_ALIASES`）。差異是 300–1700 nm 的 RMS。
`data/substrate/` 裡若有原本的 .mat，仍優先用 .mat。

| .mat 名稱 | 改用 | 來源 | RMS Δn | RMS Δk |
|---|---|---|---|---|
| MgO_g | MgO | Synowicki 2004（同一來源） | 0.006 | 0 |
| Sapphire_e_sell | Sapphire_e_Sellmeier | Malitson 1962, e 光 | 0.005 | 0 |
| Sapphire_o_sell | Sapphire_o_Sellmeier | Malitson 1962, o 光 | 0.005 | 0 |
| Sapphire_tl | Sapphire_o_Sellmeier | Malitson 1962, o 光 | 0.004 | 0 |
| SiO2_Palik | SiO2 | Malitson 1965 | < 0.001 | 0 |
| SiO2_jaw | SiO2 | Malitson 1965 | 0.005 | 0 |
| SiO2_thermal | SiO2 | Malitson 1965（資料庫沒有熱氧化層的 Herzinger 資料） | 0.006 | 0 |
| Silicon | Si | Franta 2017, 25°C | 0.026 | 0.017 |
| SiO_Palik_g | SiO | Hass & Salzberg 1954, JOSA 44, 181 | **0.10** | 0.013 |

**SiO 不夠接近**：refractiveindex.info 只有 Hass 1954 的蒸鍍 SiO，和 Palik 的 SiO 差 Δn ≈ 0.1。
需要準確的 SiO 時請放回原本的 .mat，或用色散模型擬合。

### SiO
- Hass & Salzberg 1954, J. Opt. Soc. Am. 44, 181
- 頁面：https://refractiveindex.info/?shelf=main&book=SiO&page=Hass
- `SiO.csv`：240–2500 nm，5 nm 間隔，表格 n、k 線性內插

