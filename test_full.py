"""完整测试：PP-StructureV3 (全部功能) + PaddleOCR-VL"""
import os
os.environ["PADDLE_PDX_CACHE_HOME"] = "D:/ocr"
os.environ["PADDLE_PDX_MODEL_SOURCE"] = "modelscope"
os.environ["PADDLE_PDX_HUGGING_FACE_ENDPOINT"] = "https://hf-mirror.com"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

pdf_file = r"D:\ocr\特种设备 超声波检测 第二版.pdf"

print("=" * 60)
print("测试: PP-StructureV3 完整模式 (全部14个模型)")
print("=" * 60)
from paddleocr import PPStructureV3
pipeline = PPStructureV3(device="gpu")
output = pipeline.predict(pdf_file)
for i, res in enumerate(output):
    print(f"\n--- 第 {i+1} 页 ---")
    res.print()
    res.save_to_json(save_path="output/pp_structurev3_full")
    res.save_to_markdown(save_path="output/pp_structurev3_full")
print("\n✅ PP-StructureV3 完整模式通过！")
