"""识别书籍：特种设备 超声波检测 第二版"""
import os
from pathlib import Path

os.environ["PADDLE_PDX_CACHE_HOME"] = "D:/ocr"
os.environ["PADDLE_PDX_MODEL_SOURCE"] = "modelscope"
os.environ["PADDLE_PDX_HUGGING_FACE_ENDPOINT"] = "https://hf-mirror.com"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

pdf_file = r"D:\ocr\特种设备 超声波检测 第二版.pdf"
output_dir = Path(r"D:\ocr\output\book")

print(f"📖 开始识别: {pdf_file}")
print("=" * 60)

from paddleocr import PPStructureV3

pipeline = PPStructureV3(
    device="gpu",
    use_formula_recognition=True,     # 公式识别全开
    use_seal_recognition=True,         # 印章识别全开
)

print("正在解析 PDF 页面...")
output = pipeline.predict(pdf_file)

# 逐页保存
markdown_list = []
for i, res in enumerate(output):
    page_num = i + 1
    print(f"\r  处理第 {page_num} 页...", end="", flush=True)
    
    # 保存单页结果
    res.save_to_json(save_path=str(output_dir / "pages"))
    res.save_to_markdown(save_path=str(output_dir / "pages"))
    
    # 收集 markdown 用于合并
    md_info = res.markdown
    markdown_list.append(md_info)

print(f"\n✅ 共处理 {len(markdown_list)} 页")

# 合并所有页面为完整 Markdown
print("合并页面为完整文档...")
merged_md = pipeline.concatenate_markdown_pages(markdown_list)

book_name = Path(pdf_file).stem
md_path = output_dir / f"{book_name}.md"
md_path.parent.mkdir(parents=True, exist_ok=True)
with open(md_path, "w", encoding="utf-8") as f:
    f.write(merged_md)

# 保存图片
markdown_images = []
for res in output:
    md_info = res.markdown
    markdown_images.append(md_info.get("markdown_images", {}))

for item in markdown_images:
    if item:
        for path, image in item.items():
            img_path = output_dir / path
            img_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(str(img_path))

print(f"📄 完整文档: {md_path}")
print(f"📁 逐页结果: {output_dir / 'pages'}")
print(f"📊 文件大小: {md_path.stat().st_size / 1024:.1f} KB")
print("\n🎉 识别完成!")
