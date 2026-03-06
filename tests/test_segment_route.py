import os
import base64
import requests
import numpy as np
from PIL import Image, ImageDraw
from io import BytesIO

# Путь относительно расположения скрипта
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(SCRIPT_DIR, "data", "bridges", "images", "bridge.jpg")
OUTPUT_PATH = os.path.join(SCRIPT_DIR, "data", "bridges", "output_segmented.jpg")

PROMPT = "bridge"
API_URL = "http://localhost:8000/detect-and-segment"

# === 1. Загружаем и уменьшаем изображение ===
print("🖼️ Загружаем и уменьшаем изображение...")
orig_image = Image.open(IMAGE_PATH).convert("RGB")

max_size = 1024
orig_image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
print(f"📏 Новый размер изображения: {orig_image.size}")

buffer = BytesIO()
orig_image.save(buffer, format="JPEG", quality=95)
image_bytes = buffer.getvalue()

mime_type = "image/jpeg"

encoded = base64.b64encode(image_bytes).decode("utf-8")
image_b64 = f"{mime_type};base64,{encoded}"

payload = {"image_b64": image_b64, "prompt": PROMPT}

print("📤 Отправляем base64-запрос к API...")
try:
    response = requests.post(API_URL, json=payload, timeout=300)
except requests.RequestException as e:
    print("❌ Не удалось подключиться к API:", e)
    exit(1)


print("Status code:", response.status_code)
if response.status_code != 200:
    print("❌ Ошибка: сервер вернул статус", response.status_code)
    content_type = response.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            error_data = response.json()
            print("JSON ошибки:", error_data)
        except Exception as e:
            print("Не удалось распарсить JSON:", e)
            print("Тело ответа:", response.text[:500])
    else:
        print("Тело ответа (не JSON):")
        print(response.text[:500])
    exit(1)


result = response.json()
boxes = result["boxes_xyxy"]
labels = result["labels"]
scores = result["scores"]
masks = result["yolo_masks"]

print(f"✅ Получено {len(boxes)} объектов с масками")

image_np = np.array(orig_image)
overlay = image_np.copy()
h, w = image_np.shape[:2]

mask_color = np.array([0, 255, 0], dtype=np.uint8)
alpha = 0.4

for mask_data in masks:
    mask = np.array(mask_data, dtype=np.uint8)
    if mask.shape != (h, w):
        print(f"⚠️ Размер маски {mask.shape} не совпадает с изображением {(h, w)} — пропускаем")
        continue

    colored_mask = np.zeros_like(image_np)
    colored_mask[mask == 1] = mask_color
    overlay = np.where(
        mask[:, :, None] == 1,
        (1 - alpha) * image_np + alpha * colored_mask,
        overlay
    ).astype(np.uint8)

overlay_img = Image.fromarray(overlay)
draw = ImageDraw.Draw(overlay_img)

for box, label, score in zip(boxes, labels, scores):
    x1, y1, x2, y2 = map(int, box)
    draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
    draw.text((x1, max(0, y1 - 15)), f"{label}: {score:.2f}", fill="red")


overlay_img.save(OUTPUT_PATH)
print(f"✅ Результат сегментации сохранён: {OUTPUT_PATH}")