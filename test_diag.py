"""诊断测试：先CPU验证，再排查GPU"""
import os
os.environ["PADDLE_PDX_CACHE_HOME"] = "D:/ocr"
os.environ["PADDLE_PDX_MODEL_SOURCE"] = "modelscope"
os.environ["PADDLE_PDX_HUGGING_FACE_ENDPOINT"] = "https://hf-mirror.com"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

print("=" * 60)
print("诊断 1: CPU 模式 (验证管线逻辑)")
print("=" * 60)
from paddleocr import PPStructureV3
pipeline = PPStructureV3(device="cpu")
output = pipeline.predict("general_ocr_002.png")
for res in output:
    res.print()
    res.save_to_markdown(save_path="output/diag_cpu")
print("✅ CPU 模式正常\n")

print("=" * 60)
print("诊断 2: GPU 模式 + 禁用 TRT")
print("=" * 60)
os.environ["PADDLE_PDX_USE_PIR_TRT"] = "False"
pipeline2 = PPStructureV3(device="gpu")
output2 = pipeline2.predict("general_ocr_002.png")
for res in output2:
    res.print()
    res.save_to_markdown(save_path="output/diag_gpu_no_trt")
print("✅ GPU (no TRT) 模式正常\n")
