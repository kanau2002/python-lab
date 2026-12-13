「セットアップ」
1. 仮想環境を作る（Python 3.12）
    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

2. リポジトリ直下に .env を作る（画像取得で使う）
    API_KEY=<Google Map Tiles API のキー>

3. 実行（対象は各 main.py の先頭の定数で指定する）
    python 1_google-image-downloading/main.py   # CITY
    python 2_pre-processing/main.py             # CITY（"all" で全市町村）
    python 4_post-processing/main.py            # CITY, TARGET（"Parking" or "PV"）

「Google」
〜共通〜
1. 画像取得（1_google-image-downloading）
    OUTPUT_ROOT = /Volumes/HDPH-UTV/Google/1_google-satellite-image
    ・zoom_level = 20でcoordinate計算
    ・zoom_level = 20でGoogle Map Tiles APIから256x256px/tile画像をdownload

2. 前処理（2_pre-processing）
    INPUT_ROOT = /Volumes/HDPH-UTV/Google/1_google-satellite-image
    OUTPUT_ROOT = /Volumes/T7 Touch/Google/2_pre-processing
    ・35x35tileのmosaic画像を作成
    ・zoom_level=20を0.20cm/pxへlanczosでdownsampling

〜Parking〜
3. 推論（inference）：Google Colab（A100 GPU）
    INPUT_ROOT = /Volumes/T7 Touch/Google/2_pre-processing
    OUTPUT_ROOT = /Volumes/T7 Touch/Google/Parking/3_inference
    ・推論（model_name = "r50_imnet_aug-rotation-flip_sche_lr1e-4_s0_20261122_090440_best.pth"）

4. 後処理（4_post-processing）
    TARGET = "Parking"
    INPUT_ROOT = /Volumes/T7 Touch/Google/Parking/3_inference
    OUTPUT_ROOT = /Volumes/T7 Touch/Google/Parking/4_post-processing
    ・ポリゴン化（smoothing, 1m^2未満の除去）
    ・35x35tileを33x33tileへcrop
    ・ポリゴン同士をmerge

〜PV〜
3. 推論（inference）：Google Colab（A100 GPU）
    INPUT_ROOT = /Volumes/T7 Touch/Google/2_pre-processing
    OUTPUT_ROOT = /Volumes/T7 Touch/Google/PV/3_inference
    ・推論（model_name = "r50_imnet_aug-rotation-flip_sche_lr1e-4_s0_PV_best.pth"）

4. 後処理（4_post-processing）
    TARGET = "PV"
    INPUT_ROOT = /Volumes/T7 Touch/Google/PV/3_inference
    OUTPUT_ROOT = /Volumes/T7 Touch/Google/PV/4_post-processing
    ・ポリゴン化（smoothing, 1m^2未満の除去）
    ・35x35tileを33x33tileへcrop
    ・ポリゴン同士をmerge