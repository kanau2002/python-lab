「Google」
〜共通〜
1. 画像取得（google-image-downloader）
    OUTPUT_ROOT = /Volumes/HDPH-UTV/Google/1_google-satellite-image
    ・zoom_level = 20でcoordinate計算・取得

2. 前処理（pre-processing）
    INPUT_ROOT = /Volumes/HDPH-UTV/Google/1_google-satellite-image
    OUTPUT_ROOT = /Volumes/T7 Touch/Google/2_pre-processing
    ・22x22tileのmosaic画像を作成
    ・zoom_level=20を0.20cm/pxへlanczosでdownsampling

〜Parking〜
3. 推論（inference）
    INPUT_ROOT = /Volumes/T7 Touch/Google/2_pre-processing
    OUTPUT_ROOT = /Volumes/T7 Touch/Google/Parking/3_inference
    ・model_name = "r50_imnet_aug-rotation-flip_sche_lr1e-4_s0_20261122_090440_best.pth"で推論

4. 後処理（post-processing）
    INPUT_ROOT = /Volumes/T7 Touch/Google/Parking/3_inference
    OUTPUT_ROOT = /Volumes/T7 Touch/Google/Parking/4_post-processing
    ・22x22tileを20x20tileへcropping
    ・ 

〜PV〜
3. 推論（inference）
    INPUT_ROOT = /Volumes/T7 Touch/Google/2_pre-processing
    OUTPUT_ROOT = /Volumes/T7 Touch/Google/PV/3_inference
    ・model_name = "r50_imnet_aug-rotation-flip_sche_lr1e-4_s0_PV_best.pth"で推論

4. 後処理（post-processing）
    INPUT_ROOT = /Volumes/T7 Touch/Google/PV/3_inference
    OUTPUT_ROOT = /Volumes/T7 Touch/Google/PV/4_post-processing
    ・22x22tileを20x20tileへcropping
    ・ 


・Google Map Tiles API側で枚数制限があるため、このフローは常に手動で行う