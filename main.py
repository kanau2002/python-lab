# 前処理（pre-processing）→ 推論（inference）を順番に実行するエントリポイント。
# パラメーターは各フォルダの main.py に書かれている値をそのまま使う。

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

# 上から順に実行する
SCRIPTS = ["pre-processing/main.py", "inference/main.py"]


if __name__ == "__main__":
	for script in SCRIPTS:
		print(f"===== start: {script} =====", flush=True)
		result = subprocess.run([sys.executable, str(BASE_DIR / script)])
		if result.returncode != 0:
			sys.exit(f"{script} が失敗したため中断しました（終了コード: {result.returncode}）")

	print("===== 全処理 完了 =====")
