"""
PaddleOCR 3.7.0 最新 API 示例
支持: 通用OCR / PP-StructureV3 文档解析 / PaddleOCR-VL 文档解析
环境: D:\anaconda3\envs\ocr
模型缓存: D:\ocr\official_models\
"""
import os
from pathlib import Path

# 国内镜像加速 + 模型缓存目录
os.environ["PADDLE_PDX_CACHE_HOME"] = "D:/ocr"
os.environ["PADDLE_PDX_MODEL_SOURCE"] = "modelscope"
os.environ["PADDLE_PDX_HUGGING_FACE_ENDPOINT"] = "https://hf-mirror.com"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

# ============================================================
# 方式 1: PP-StructureV3 — 复杂文档结构化解析
#   适用于: PDF/扫描件 → Markdown/JSON/Word
#   包含: 版面分析 + OCR + 表格识别 + 公式识别
# ============================================================
def test_pp_structurev3(input_path, output_dir="output"):
    from paddleocr import PPStructureV3

    pipeline = PPStructureV3(device="gpu")
    output = pipeline.predict(input_path)

    for i, res in enumerate(output):
        print(f"\n--- 第 {i+1} 页 ---")
        res.print()
        res.save_to_json(save_path=f"{output_dir}/pp_structurev3")
        res.save_to_markdown(save_path=f"{output_dir}/pp_structurev3")

    print(f"\n✅ PP-StructureV3 结果已保存至 {output_dir}/pp_structurev3/")


# ============================================================
# 方式 2: PaddleOCR-VL — 视觉语言模型文档解析
#   适用于: 复杂文档图片/PDF (109种语言)
#   包含: 版面分析 + VLM识别(文本/表格/公式/图表)
# ============================================================
def test_paddleocr_vl(input_path, output_dir="output"):
    from paddleocr import PaddleOCRVL

    pipeline = PaddleOCRVL(device="gpu")
    output = pipeline.predict(input_path)

    for i, res in enumerate(output):
        print(f"\n--- 第 {i+1} 页 ---")
        res.print()
        res.save_to_json(save_path=f"{output_dir}/paddleocr_vl")
        res.save_to_markdown(save_path=f"{output_dir}/paddleocr_vl")

    print(f"\n✅ PaddleOCR-VL 结果已保存至 {output_dir}/paddleocr_vl/")


# ============================================================
# 方式 3: 基础 OCR — 纯文字识别 (兼容旧版 API 风格)
#   适用于: 简单图片文字提取
# ============================================================
def test_basic_ocr(input_path, output_dir="output"):
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(lang="ch")
    result = ocr.predict(input=input_path)

    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/ocr_result.txt", "w", encoding="utf-8") as f:
        for res in result:
            res.print()
            # 新版 API: 通过 res.json["rec_texts"] 获取识别文本
            if hasattr(res, "json") and "rec_texts" in res.json:
                for text in res.json["rec_texts"]:
                    f.write(text + "\n")

    print(f"\n✅ 基础OCR结果已保存至 {output_dir}/ocr_result.txt")


# ============================================================
# 执行测试
# ============================================================
if __name__ == "__main__":
    import sys

    # 默认测试文件
    pdf_file = r"D:\ocr\特种设备 超声波检测 第二版.pdf"
    img_file = r"D:\ocr\general_ocr_002.png"

    print("PaddleOCR 3.7.0 测试")
    print("=" * 50)

    # 选择一个测试
    if len(sys.argv) > 1:
        mode = sys.argv[1]
    else:
        mode = "structure"  # 默认: PP-StructureV3

    if mode == "ocr":
        test_basic_ocr(img_file)
    elif mode == "structure":
        test_pp_structurev3(pdf_file)
    elif mode == "vl":
        test_paddleocr_vl(pdf_file)
    else:
        print(f"用法: python 1.py [ocr|structure|vl]")
        print(f"  ocr       - 基础文字OCR")
        print(f"  structure - PP-StructureV3 文档解析")
        print(f"  vl        - PaddleOCR-VL 视觉语言模型")