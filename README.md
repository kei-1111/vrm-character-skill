# vrm-character-skill

アニメ調のキャラクターの設定画から、骨、表情、揺れの付いた着せ替え用の3Dモデル（VRM 1.0）を作る、Claude 用の Skill と道具です。

## 使い方

1. このリポジトリを Claude Code で開く。`.claude/skills/vrm-character/` が Skill として読み込まれる。
2. 「新しいキャラの3Dモデルを作りたい」と頼む。最初に、必要な絵と、画像生成に貼る文章が出てくる。
3. 絵を画像生成で作り、元の大きさのまま渡す。
4. Claude が作って、1周ごとに絵を見せる。気になる所を言う。

別のリポジトリで使う時は、`.claude/skills/vrm-character/` をフォルダごと、そのリポジトリの同じ場所に写します。

## 中身

- [手順の全体（SKILL.md）](.claude/skills/vrm-character/SKILL.md)
- [必要な絵の一覧](.claude/skills/vrm-character/prompts/drawings.md)
- [詳しい手順](.claude/skills/vrm-character/docs/workflow.md)
- [うまくいかなかった所と直し方](.claude/skills/vrm-character/docs/fixes.md)
- [人が決めること](.claude/skills/vrm-character/docs/decisions.md)
- [入っている物の条件](.claude/skills/vrm-character/LICENSES.md)

## 確かめたこと

- 前のキャラの部品7つから書き出し直し、点の位置の差が0mm、どの向きの絵でも違う画素が20画素より少ないことを確かめた。
- 絵なしの見本のキャラを、素体から VRM まで作り、書き出しの点検でエラーが0件、26の姿勢と14の表情が動くことを確かめた。
- 見本のキャラを角度の分かっている設定画のように描き、手順書のコマンドのとおりに測った。斜めの角度は0.5度以内、縮尺は0.5%以内で当たり、わざと悪くした物との差も出た。

まだ確かめていないこと: 絵から新しいキャラを最後まで作ること。文章のひな形を、新しいキャラの説明で画像生成に通すこと。Windows と Mac で動かすこと。
