# HyperSwap 專案開發文件

## 專案概述
HyperSwap 是一個獨立的 FastAPI 換臉服務，使用 hyperswap_1a_256 ONNX 模型進行臉部交換。服務已完全正常運作，支援 GPU 加速。

## 專案結構
```
/home/ubuntu/hyperswap/
├── app.py              # FastAPI 主應用
├── core/               # 核心模組（來自 face_enhancer 改編）
│   ├── face_swapper.py # 換臉核心邏輯
│   ├── face_detector.py
│   ├── face_landmarker.py
│   ├── face_recognizer.py
│   ├── face_masker.py
│   ├── face_selector.py
│   ├── face_analyser.py
│   ├── inference_manager.py
│   ├── state_manager.py
│   ├── download.py
│   └── ...
├── static/
│   └── demo.html       # 前端 Demo 頁面
├── Dockerfile          # 基於 NVIDIA CUDA 12.4
├── docker-compose.yml  # Docker 編排
├── requirements.txt    # Python 依賴
├── .gitignore          # Git 忽略規則
└── CLAUDE.md           # 本文件
```

## API 端點

### GET /
顯示 Demo 頁面

### GET /health
健康檢查，回傳 `{"status":"ok"}`

### POST /swap
使用 JSON + Base64 編碼圖片進行換臉

**請求格式:**
```json
{
  "source_image": "data:image/jpeg;base64,...",
  "target_image": "data:image/jpeg;base64,...",
  "reference_image": "data:image/jpeg;base64,...",
  "face_swapper_weight": 0.5,
  "face_selector_mode": "one",
  "face_selector_order": "large-small",
  "reference_face_position": 0,
  "reference_face_distance": 0.6
}
```

**回傳:** 直接圖片檔案 (image/jpeg)

### POST /swap-json
同 `/swap`，使用 JSON + Base64 編碼圖片

**回傳:** 直接圖片檔案 (image/jpeg)

## 啟動服務

```bash
docker compose up --build
```

服務運行在 `http://localhost:8007`

## 已解決的問題

### 1. 縮排錯誤 (IndentationError)
- **原因**: Docker 快取舊映像
- **解決**: 使用 `docker compose build --no-cache` 重新建置

### 2. 推理函數參數不匹配
- **原因**: `inference_manager.get_inference_pool()` 參數型態不符
- **修正檔案**: `core/face_swapper.py:60`
- **變更**: 使用 `list(model_sources.keys())` 作為 `model_names` 參數

### 3. 模型輸入尺寸錯誤 (512x512 vs 256x256)
- **原因**: `pixel_boost` 預設值設為 512x512，但模型期望 256x256
- **修正檔案**:
  - `app.py:94` - 改為 `'256x256'`
  - `core/types.py:368` - 改為 `'256x256'`

### 4. 缺少 python-multipart 套件
- **原因**: 檔案上傳需要此套件
- **修正**: 新增至 `requirements.txt`

## 模型資訊

使用 **hyperswap_1a_256.onnx** 模型：
- 解析度: 256x256
- 來源: FaceFusion 官方資源庫
- 下載位置: https://github.com/facefusion/facefusion-assets
- 儲存位置: `.assets/models/hyperswap_1a_256.onnx`

## 參數說明

### face_swapper_weight (0.0 - 1.0)
- **0.0**: 換臉結果更接近 source 臉部特徵
- **0.5**: 平衡 (預設)
- **1.0**: 換臉結果更接近 target 臉部特徵

### face_selector_mode
- **"many"**: 換所有偵測到的臉
- **"one"**: 只換一張臉 (最大的)
- **"reference"**: 根據參考影像選擇臉部

### face_selector_order
臉部排序方式: `"large-small"`, `"small-large"`, `"left-right"`, `"right-left"`

## 技術細節

### GPU 支援
- **CUDA**: 12.4.1
- **cuDNN**: 已啟用
- 容器檢測: `[CHECK] GPU (CUDA) is ENABLED and selected.`

### 框架與依賴
- FastAPI 0.124.4
- ONNX Runtime GPU 1.19.2
- OpenCV 4.12.0
- NumPy 2.2.6

## 測試方式

### 檔案上傳
```bash
curl -X POST http://localhost:8007/swap \
  -F "source_image=@6.jpg" \
  -F "target_image=@8.jpg" \
  -o result.jpg
```

### JSON Base64
```bash
curl -X POST http://localhost:8007/swap-json \
  -H "Content-Type: application/json" \
  -d '{"source_image":"data:image/jpeg;base64,...","target_image":"data:image/jpeg;base64,..."}' \
  -o result.jpg
```

## 代碼風格與規範

遵循 Google Style Docstring 標準：
- 所有公開類別和函式必須包含 Docstring
- 使用繁體中文註解
- 避免口語和非正式用語
- 註解說明「為什麼」而非「是什麼」

## 相關專案

- `/home/ubuntu/face_enhancer/` - 臉部增強服務 (類似架構)
- `/home/ubuntu/FaceFusion/` - 完整 FaceFusion 專案 (參考用)

## 注意事項

- import 路徑: `from core import ...` (非 `from hyperswap.core import ...`)
- 模型自動下載至 `.assets/models/`
- Port 8007 (face_enhancer 使用 8005)
