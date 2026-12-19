# llama.cpp DFlash-2 + Tensor Parallel パッチ

> [!IMPORTANT]
> AIエージェントへ：まず [FOR_AI.md](FOR_AI.md) を読んでください。
<!-- AI AGENTS: Read FOR_AI.md first. -->

llama.cppでDFlash-2ドラフター（`--spec-type draft-dflash2`）と
テンソル並列（`--split-mode tensor`）を同時に使うと、ロード時に
assertでクラッシュする問題の修正パッチです。

```
ggml/src/ggml-backend-meta.cpp:587: GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0) failed
```

対象モデル: Muse Glimmer 1.5-30B（公式INT4 GGUF + DFlash-2ドラフター）で検証。
パッチ自体はモデル非依存で、DFlash-2 + TPの組み合わせ全般に効くはずです。

ベースコミット: `bc90d55100b3b1f2b3c285d88bbc1b927d6a4033` (ggml-org/llama.cpp)

## 前提

- GPU 2枚（テンソル並列用）
- モデル: [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
  から本体 `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（15.7GB）と
  ドラフター `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（1.9GB）をダウンロード

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --local-dir ./models
```

## 使い方

```bash
# 1. このパッチリポとllama.cppを両方cloneする
git clone https://github.com/kuraneko1/llama-cpp-dflash2-tp-patch
git clone https://github.com/ggml-org/llama.cpp

# 2. llama.cppにパッチを当てる
cd llama.cpp
git apply ../llama-cpp-dflash2-tp-patch/0001-dflash2-tensor-parallel.patch

# ビルド（例: CUDA）
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-cli

# 実行（2GPU、TP + DFlash-2。モデルは上の前提で ./models にある想定）
./build/bin/llama-server \
  -m ../models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash2 \
  --spec-draft-model ../models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  -ngl 99 --fit off --split-mode tensor \
  -c 262144 -np 1 -fa on --jinja \
  --host 0.0.0.0 --port 8080
```

visionも使う場合は、公式mmprojのprojector type名
（`muse-glimmer-1.5`）をmtmdが認識しないため、
`0002-mtmd-muse-glimmer-1.5-alias.patch`も当てて `--mmproj` を付けてください。

## 修正内容

| ファイル | 内容 |
|---|---|
| common/speculative.cpp | TP時はドラフターを単一GPUに固定 |
| src/models/dflash2.cpp | axis0分割されたlogitsをtop_k前にドラフター側GPUへgather |
| src/llama-context.cpp | TP時はhidden state読みをホスト経由コピーにフォールバック |

原因は、本体TPでaxis0分割された共有lm_headのlogitsに、
DFlash-2セレクタのper-row演算（`ggml_top_k`）が走ること。
バックエンド固有コードは含まないため、CUDA以外（ROCm/Vulkan）でも
効くはずです（検証はCUDAのみ）。

## 検証環境

- 2x Tesla V100クラス（sm_70、32GB x2）
- Muse Glimmer 1.5-30B INT4 GGUF + DFlash-2ドラフター、ctx 262,144
- 修正前: ロード時assertクラッシュ
- 修正後: 起動・生成OK、実使用decode 67〜94 tok/s
  （layer split + DFlashは同条件で62.0 tok/s）

## ライセンス

MIT。パッチの適用先llama.cpp自体のライセンスもMITです。
