"""
PaddleOCR 3.x 测试脚本
同时测试 PaddleOCR-VL (doc_parser) 和 PP-StructureV3
"""
import os
import sys

# 设置模型缓存目录 + 国内镜像加速
os.environ["PADDLE_PDX_CACHE_HOME"] = "D:/ocr"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["PADDLE_PDX_MODEL_SOURCE"] = "modelscope"        # 首选 modelscope.cn（国内快）
os.environ["PADDLE_PDX_HUGGING_FACE_ENDPOINT"] = "https://hf-mirror.com"  # HF 国内镜像

from pathlib import Path
from paddleocr import PaddleOCRVL, PPStructureV3

pdf_file = r"D:\ocr\特种设备 超声波检测 第二版.pdf"
output_dir = Path(r"D:\ocr\output")

print("=" * 60)
print("测试 1: PP-StructureV3 (复杂文档解析)")
print("=" * 60)

try:
    pipeline = PPStructureV3(device="gpu")
    print("PP-StructureV3 初始化成功!")
    output = pipeline.predict(pdf_file)
    for i, res in enumerate(output):
        print(f"\n--- 第 {i+1} 页 ---")
        res.print()
        res.save_to_json(save_path=str(output_dir / "pp_structurev3"))
        res.save_to_markdown(save_path=str(output_dir / "pp_structurev3"))
    print("\n✅ PP-StructureV3 测试完成!")
except Exception as e:
    print(f"❌ PP-StructureV3 测试失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("测试 2: PaddleOCR-VL (文档解析)")
print("=" * 60)

try:
    pipeline = PaddleOCRVL(device="gpu")
    print("PaddleOCR-VL 初始化成功!")
    output = pipeline.predict(pdf_file)
    for i, res in enumerate(output):
        print(f"\n--- 第 {i+1} 页 ---")
        res.print()
        res.save_to_json(save_path=str(output_dir / "paddleocr_vl"))
        res.save_to_markdown(save_path=str(output_dir / "paddleocr_vl"))
    print("\n✅ PaddleOCR-VL 测试完成!")
except Exception as e:
    print(f"❌ PaddleOCR-VL 测试失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("所有测试完成!")
print("=" * 60)
