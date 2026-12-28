# 前のキャラの実物（読む参考）

白い髪にセーラー服のキャラを、35周直して仕上げた時の物です。**このキャラ専用なので、そのままでは動きません。** 数字は絵から読んだ値で、場所は `/home/user/w` に固定してあり、読み込む数値ファイル（`.npz`、`.json`）も入っていません。作り方をまねする時に読みます。

- `character.json`: `tools/` に渡していた設定の実物。絵とモデルを `drawings/` と `parts/` に置けば使える。
- `scripts/`: 部品を作ったスクリプト。元の材料が全部そろった物は、モデルの一式 `dressup-v1` の `source/` にある。

| 作りたい所 | 読むファイル |
|---|---|
| 体の変形、中指の骨、首の太さ | `body.py`、`sub.py`、`base.py` |
| 頬とあごの面、鼻、唇 | `face.py`、`facesmooth.py` |
| 目、まつ毛、口、表情の動き | `expr.py` |
| 髪の外形、束、線、つや | `hair5.py`、`hairlines.py`、`cheek.py`、`tufttip.py`、`clearface.py` |
| 髪が肌やえりに落とす影 | `hairskin.py`、`bangshadow.py`、`backshadow.py` |
| えり、そで、スカーフ、脇 | `top.py`、`sleevefit.py`、`armw.py` |
| ひだ、雲の模様、揺れ骨 | `skirt.py` |
| 靴下と靴 | `legwear.py` |
| 光で動く影 | `shade.py`（使いやすくした物が `build/paint.py` の `shift_map`） |
| 書き出し | `gio.py`、`asm.py`（使いやすくした物が `build/partglb.py` と `build/tovrm.py`） |

ファイルの中に「何周目に、なぜこう直したか」が書いてあります。似た所で困った時は、先に探してください。
