"""快速验证脚本 — 逐步测试"""
import os
os.environ["PADDLE_PDX_CACHE_HOME"] = "D:/ocr"
os.environ["PADDLE_PDX_MODEL_SOURCE"] = "modelscope"
os.environ["PADDLE_PDX_HUGGING_FACE_ENDPOINT"] = "https://hf-mirror.com"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

print("=" * 50)
print("测试: 基础 OCR (仅2个模型)")
print("=" * 50)
from paddleocr import PaddleOCR
ocr = PaddleOCR(lang="ch", device="gpu")
result = ocr.predict("general_ocr_002.png")
for res in result:
    res.print()
print("\n✅ 基础 OCR 通过！\n")

print("=" * 50)
print("测试: PP-StructureV3 关闭公式识别 (省显存)")
print("=" * 50)
from paddleocr import PPStructureV3
pipeline = PPStructureV3(
    device="gpu",
    use_formula_recognition=False,       # 关闭公式识别省显存
    use_seal_recognition=False,           # 关闭印章识别
)
output = pipeline.predict("general_ocr_002.png")
for res in output:
    res.print()
    res.save_to_markdown(save_path="output/pp_structurev3")
print("\n✅ PP-StructureV3 通过！\n")
