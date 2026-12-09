# СВЕТ-1（スヴェート・アジン）— 見て聴ける LLM 推論エンジン

[English README](README.md)

> **パネルのロシア語（キリル文字）について**
> СВЕТ-1 の見た目はソ連のコンピュータ **БЭСМ-6（BESM-6）** を参考にしているため、パネルの表記を当時のソ連製の機械と同じようにロシア語（キリル文字）にしています。「СВЕТ（スヴェート）」はロシア語で「光」という意味です。
> 各表記の横には選んだ表示言語での説明が付いています。各区画の意味は下の「[パネルの見方](#パネルの見方)」の表で確認できます。

СВЕТ-1 は小さな言語モデルを CPU で動かし、**計算したすべての値**を光と音に変えます。
前面パネルのランプから計算の様子が漏れ出ていた、BESM-6 のような昔のコンピュータに着想を得ています。

パネルの光も音も飾りのアニメーションではなく、次の語を生成するときにエンジンが実際に計算した値そのものから作っています。

- **演算結果1個 ＝ 音の1サンプル。** 0.5B 規模のモデルは1トークンあたり約64万個の値を出すので、44.1kHz では1トークンに約14秒かかります（2〜64倍速に切り替え可能）。
- **インストール不要。** 実行ファイル1つと `web` フォルダだけで動き、Python や GPU は要りません。フォルダごと別の PC や USB メモリへ移せます。
- **多言語 UI**（日本語 / English / 简体中文）と、言語ごとのおすすめモデル。
- 画面と音を WebM で**録画**でき、そのまま動画サイトに投稿できます。

## 使い方

1. [Releases](https://github.com/yoshi3110/SVET-1/releases) から、お使いの OS 用の zip をダウンロードして展開します。
2. `SVET-1.exe`（Windows）または `./SVET-1`（Linux / macOS）を実行します。黒いウィンドウが開き、ブラウザにパネルが表示されます。
   - Windows で「PC を保護しました」と出たら「詳細情報」→「実行」を押してください（署名のない実行ファイルのため表示されます）。
   - macOS では署名のないアプリが止められます。`SVET-1` を右クリック →「開く」とするか、一度だけ `xattr -d com.apple.quarantine SVET-1` を実行してください。
3. 右側の「モデル」から選んで「ダウンロード」を押すと、`model` フォルダに保存されます。
4. 文章を入れて「開始 ▶」を押します。終了するときは黒いウィンドウを閉じます。

## おすすめモデル

| 表示言語 | モデル | サイズ | ライセンス |
|---|---|---|---|
| 日本語 | [Sarashina2.2 0.5B Instruct](https://huggingface.co/sbintuitions/sarashina2.2-0.5b-instruct-v0.1) | 1.6 GB | MIT |
| English | [SmolLM2 360M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | 0.7 GB | Apache-2.0 |
| English（極小） | [SmolLM2 135M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | 0.3 GB | Apache-2.0 |
| 中文ほか | [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 1.0 GB | Apache-2.0 |

次の条件を満たすモデルなら、`model/<名前>/` に手動で置いて使えます。
- アーキテクチャが `llama` / `qwen2` / `mistral`（`config.json`）
- 重みが `*.safetensors`（bf16 / f16 / f32）
- トークナイザが `tokenizer.model`（SentencePiece）または `tokenizer.json`（バイトレベル BPE）

対話形式はトークナイザから自動判別します（ChatML `<|im_start|>…` または Sarashina 形式 `<|user|>…`）。どちらでもないモデルは「続きを書く」モードで使ってください。

## パネルの見方

| 区画 | 意味 |
|---|---|
| СЛОЙ | 計算中の層 |
| ОПЕРАЦИЯ | 演算の種類（埋め込み、正規化、Q/K/V、注意スコアと重み付け和、出力射影、FFN のゲート/アップ/活性化/ダウン、語彙スコア） |
| АДРЕС | いま出力している値の番号（2進数） |
| РЕГИСТР | 最新の値の float16 ビット（明るさ＝そのビットが1だった時間の割合） |
| ОЗУ | 計算中の演算の出力。1灯＝1値（長いものは圧縮） |
| ПОТОК | 各層を通過したあとの残差ストリーム |
| ВНИМАНИЕ | 直近32語への注意 |
| ПРОГНОЗ | 次の語の候補と確率 |
| ЛЕНТА | トークン番号の穿孔と、読んだ文字・書いた文字 |

**音**は3系統を混ぜられます。値のビットを1bit音として出す「ビット直結」、値をそのまま波形にする「波形直結」、値から音程を決める4声の「4ch音源」（注意機構＝パルス1、FFN＝パルス2、層の深さ＝三角波ベース、語彙スコア＝ノイズ、語の決定＝ベル）です。

## 動作環境

| | 最低 | 推奨 |
|---|---|---|
| CPU | 2コア | 4コア以上（録画や高速再生時） |
| メモリ | 4 GB | 8 GB |
| ストレージ | 空き 2 GB | ＋録画ファイル分 |
| ブラウザ | Chrome / Edge（Firefox・Safari もおおむね動作） | |

## ソースからのビルド

Go 1.22 以上が必要です。ほかの依存はありません。

```sh
git clone https://github.com/yoshi3110/SVET-1.git
cd SVET-1
go build -o SVET-1 .             # いまの OS 向け
./build.sh                       # Windows / Linux / macOS 向けの配布フォルダと zip を dist/ に作成
```

起動オプション: `-port 8765`、`-nobrowser`、`-dir <フォルダ>`

画面（`web/`）は素の HTML / JavaScript なので、ビルドし直さずに改造できます。実行ファイルの隣に `web` フォルダがあればそれを使い、なければ内蔵の画面を使います。
UI の文言は `web/i18n.js` にあり、言語を増やすときはそこに1ブロック追加するだけです。

## 仕組み

- `model.go` — Go で書いた素朴な Llama / Qwen2 の推論（RMSNorm、RoPE、GQA、SwiGLU）。途中の値をすべて順番に記録します。
- `tokenizer.go` — SentencePiece の `tokenizer.model` 読み込み（Unigram / BPE、正規化テーブル、バイトフォールバック）。
- `hftok.go`、`regex.go` — `tokenizer.json` のバイトレベル BPE と、前処理用の小さな正規表現エンジン。
- `gen.go` — サンプリングと、画面へ送るバイナリ形式。
- `web/app.js` — パネルの描画（Canvas）と音の合成（Web Audio）。音声の時計に同期して動きます。

計算結果は Hugging Face transformers と相対誤差 約3×10⁻⁶ で一致し、トークン分割は `tests/` のテストセットで sentencepiece / tokenizers と完全に一致します。

## ライセンス

Copyright (c) 2026 Yoshi3110 (LaboNijidra)

MIT（[LICENSE](LICENSE)）。第三者の表記は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
モデルの重みはこのプロジェクトに含まれません。ダウンロードした各モデルにはそれぞれのライセンスが適用されます。
