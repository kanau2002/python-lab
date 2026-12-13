# Google 衛星画像の処理パイプライン（Parking / PV）

Google Map Tiles API で取得した衛星画像を前処理し、推論結果（Parking / PV のマスク）を市町村ごとのポリゴン（GeoPackage）にまとめるまでのコードです。

## 処理の流れ

| # | 処理 | 場所 | 主な内容 |
|---|---|---|---|
| 1 | 画像取得 | `1_google-image-downloading/` | zoom 20 の 256×256 px タイルを取得 |
| 2 | 前処理 | `2_pre-processing/` | 35×35 タイルのモザイクを作り、0.2 m/px に縮小 |
| 3 | 推論 | Google Colab（A100 GPU） | モザイクごとにマスクを推論 |
| 4 | 後処理 | `4_post-processing/` | マスクをポリゴン化し、市町村ごとの GeoPackage にする |

推論（3）のコードはこのリポジトリにはありません。

## セットアップ

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

リポジトリ直下に `.env` を作り、Google Map Tiles API のキーを書きます（画像取得で使います。git には入りません）。

```
API_KEY=<Google Map Tiles API のキー>
```

画像取得では、市町村の範囲を `1_google-image-downloading/input_boundary/` にある国土数値情報の行政区域データ（N03）から求めます。このデータも git には入っていないので、別途置いてください。

## 実行

各段階の `main.py` の先頭にある定数で対象を指定してから実行します。

```bash
python 1_google-image-downloading/main.py
python 2_pre-processing/main.py
python 4_post-processing/main.py
```

| 段階 | 主な定数 |
|---|---|
| 1. 画像取得 | `CITY`（市町村名）、`MAX_TILES`（1 回の実行で取得する最大枚数。`"free"` で上限なし）、`CHECK_START`（取得を始めるタイルの番号。`"all"` で最初から） |
| 2. 前処理 | `CITY`（`"all"` で全市町村） |
| 4. 後処理 | `CITY`（`"all"` で全市町村）、`TARGET`（`"Parking"` または `"PV"`） |

## 各段階の詳細

### 1. 画像取得（`1_google-image-downloading/`）

- 出力：`/Volumes/HDPH-UTV/Google/1_google-satellite-image/<市町村>_downloading/`
- zoom 20 で市町村の範囲にかかるタイル座標を計算し、Google Map Tiles API から 256×256 px のタイル（`tile_z20_x*_y*.tif`）を取得する
- 取得済みのタイルは飛ばすので、途中で止まっても続きから取得できる
- 前処理は名前に `_downloading` を含むフォルダを処理しない。取得が終わったら、フォルダ名から `_downloading` を外す

### 2. 前処理（`2_pre-processing/`）

- 入力：`/Volumes/HDPH-UTV/Google/1_google-satellite-image/<市町村>/`
- 出力：`/Volumes/T7 Touch/Google/2_pre-processing/<市町村>/mosaic_group_*.tif`
- 35×35 タイルのモザイクを、隣と 1 タイルずつ重なるように 33 タイル刻みで作る
- Lanczos で 0.2 m/px に縮小する
- 出力フォルダにファイルがある市町村は、処理済みとして飛ばす

### 3. 推論（Google Colab、A100 GPU）

- 入力：`/Volumes/T7 Touch/Google/2_pre-processing/<市町村>/`
- 出力：`/Volumes/T7 Touch/Google/<TARGET>/3_inference/<市町村>/`

| TARGET | モデル |
|---|---|
| Parking | `r50_imnet_aug-rotation-flip_sche_lr1e-4_s0_20261122_090440_best.pth` |
| PV | `r50_imnet_aug-rotation-flip_sche_lr1e-4_s0_PV_best.pth` |

### 4. 後処理（`4_post-processing/`）

- 入力：`/Volumes/T7 Touch/Google/<TARGET>/3_inference/<市町村>/`
- 出力：`/Volumes/T7 Touch/Google/<TARGET>/4_post-processing/<市町村>.gpkg`
- マスクをポリゴン化し、輪郭を平滑化して 1 m² 未満のポリゴンを除く
- モザイクの重なりを除いて、35×35 タイルを 33×33 タイルに切り取る
- モザイクの継ぎ目で分かれたポリゴンを結合する
- 出力の gpkg がある市町村は、処理済みとして飛ばす
- 面積は付けない。市町村ごとの gpkg を行政界で切り取って 1 つにまとめ、面積を付けるのは `others/gpkgs_to_gpkg/`

## ディレクトリ構成

```
.
├── 1_google-image-downloading/   1. 画像取得（input_boundary/ に行政区域データ）
├── 2_pre-processing/             2. 前処理
├── 4_post-processing/            4. 後処理
├── others/                       分析・検証用のスクリプト
├── requirements.txt
└── .env                          API キー（git 管理外）
```

各段階は `main.py`（定数と処理の流れ）と `utils/`（処理の本体）からなります。定数は `main.py` の先頭だけに置き、`utils/` の関数には引数で渡します。
