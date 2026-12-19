# FOR_AI

llama.cppにDFlash-2 + Tensor Parallel修正パッチを適用する手順。

## 手順
1. llama.cppをcloneし、ベースコミット `bc90d5510` 付近であることを確認する。
   大きく離れている場合、パッチが当たらない可能性がある。その場合は
   READMEの修正内容表を見て、手作業で同等の変更を入れる。
2. `git apply 0001-dflash2-tensor-parallel.patch` を実行する。
3. vision（mmproj）も使う場合のみ `0002-mtmd-muse-glimmer-1.5-alias.patch` も当てる。
4. 通常通りビルドする（CUDA: `-DGGML_CUDA=ON`、ROCm: `-DGGML_HIP=ON`、Vulkan: `-DGGML_VULKAN=ON`）。
5. `--split-mode tensor --spec-type draft-dflash2 --spec-draft-model <drafter.gguf>` で起動し、
   ロード時assertが出ないことと生成できることを確認する。

## ハードルール
- パッチ適用前に `git status` で作業ツリーがクリーンか確認する。
- 既存の未コミット変更を上書き・revertしない。
- 認証情報を出力・記録しない。

## トラブル切り分け
- `git apply` が失敗する: ベースコミットとの差分。`git apply --3way` を試すか、
  対象3ファイル（common/speculative.cpp、src/models/dflash2.cpp、
  src/llama-context.cpp）に手作業で同等変更を入れる。
- 起動はするが遅い: ドラフターは単一GPU固定になる仕様。本体TPのall-reduceが
  ボトルネックになり得る。layer split + DFlashと比較して選ぶ。
