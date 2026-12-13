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
    INPUT_ROOT = /Volumes/T7 Touch/Google/PV/3_inference
    OUTPUT_ROOT = /Volumes/T7 Touch/Google/PV/4_post-processing
    ・ポリゴン化（smoothing, 1m^2未満の除去）
    ・35x35tileを33x33tileへcrop
    ・ポリゴン同士をmerge