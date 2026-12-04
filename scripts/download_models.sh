#!/bin/bash
set -e

mkdir -p models

echo "=================================================="
echo "  LiveChat AI - 完全版モデルの自動ダウンロード"
echo "=================================================="

# 1. LivePortrait 3D表情駆動モデル群 (ステップB 本格3D立体エンジン)
echo "[1/4] LivePortrait 3D立体表情駆動モデル群を確認中..."

if [ ! -s "models/live_portrait_feature_extractor.onnx" ] || [ $(stat -c%s "models/live_portrait_feature_extractor.onnx" 2>/dev/null || stat -f%z "models/live_portrait_feature_extractor.onnx" 2>/dev/null || echo 0) -lt 2000000 ]; then
    echo "  -> Feature Extractor をダウンロード中 (約3.3MB)..."
    rm -f models/live_portrait_feature_extractor.onnx
    wget -q --show-progress -O models/live_portrait_feature_extractor.onnx "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_feature_extractor.onnx"
fi

if [ ! -s "models/live_portrait_motion_extractor.onnx" ] || [ $(stat -c%s "models/live_portrait_motion_extractor.onnx" 2>/dev/null || stat -f%z "models/live_portrait_motion_extractor.onnx" 2>/dev/null || echo 0) -lt 50000000 ]; then
    echo "  -> Motion Extractor (3D姿勢・表情抽出) をダウンロード中 (約63MB)..."
    rm -f models/live_portrait_motion_extractor.onnx
    wget -q --show-progress -O models/live_portrait_motion_extractor.onnx "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_motion_extractor.onnx"
fi

if [ ! -s "models/live_portrait_generator.onnx" ] || [ $(stat -c%s "models/live_portrait_generator.onnx" 2>/dev/null || stat -f%z "models/live_portrait_generator.onnx" 2>/dev/null || echo 0) -lt 150000000 ]; then
    echo "  -> 3D Generator (立体顔生成エンジン) をダウンロード中 (約222MB)..."
    rm -f models/live_portrait_generator.onnx
    wget -q --show-progress -O models/live_portrait_generator.onnx "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_generator.onnx"
fi
echo "✓ LivePortrait 3D立体エンジンモデル準備完了。"

# 2. GFPGAN v1.4 超解像・目元高画質化 (約340MB 完全バイナリ)
if [ ! -s "models/GFPGANv1.4.onnx" ] || [ $(stat -c%s "models/GFPGANv1.4.onnx" 2>/dev/null || stat -f%z "models/GFPGANv1.4.onnx" 2>/dev/null || echo 0) -lt 300000000 ]; then
    echo "[2/2] GFPGAN v1.4 超解像モデルをダウンロード中 (約340MB)..."
    rm -f models/GFPGANv1.4.onnx
    wget -q --show-progress -O models/GFPGANv1.4.onnx "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx"
else
    echo "✓ GFPGAN v1.4 超解像モデルは準備完了です。"
fi

echo "=================================================="
echo "  🎉 512pxネイティブ高解像度モデルが正常に揃いました！"
echo "  (128px / 256px 旧世代モデルは完全撤廃済み)"
echo "=================================================="
