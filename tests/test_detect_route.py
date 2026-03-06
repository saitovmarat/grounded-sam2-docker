# test_api.py
import os
import base64
import requests
from PIL import Image, ImageDraw

# --- Настройки ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(SCRIPT_DIR, "data", "bridges", "images", "bridge.jpg")
OUTPUT_PATH = os.path.join(SCRIPT_DIR, "data", "bridges", "output_detected.jpg")
PROMPT = "bridge"
API_URL = "http://localhost:8000/detect"

# --- Загрузка и (опционально) уменьшение изображения ---
print("🖼️ Загружаем изображение...")
image = Image.open(IMAGE_PATH).convert("RGB")

# Опционально: уменьшаем, если слишком большое (рекомендуется)
max_size = 1024
if max(image.size) > max_size:
    image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    print(f"📏 Изображение уменьшено до: {image.size}")

# --- Кодирование в base64 ---
buffer = image.tobytes()  # НЕ нужно — PIL не поддерживает tobytes для этого
# Вместо этого сохраняем в буфер:
from io import BytesIO
buf = BytesIO()
image.save(buf, format="JPEG", quality=95)
image_bytes = buf.getvalue()

mime_type = "image/jpeg"
encoded = base64.b64encode(image_bytes).decode("utf-8")
image_b64 = f"{mime_type};base64,{encoded}"

# --- Отправка запроса ---
payload = {"image_b64": image_b64, "prompt": PROMPT}

print("📤 Отправляем запрос к API /detect...")
try:
    response = requests.post(API_URL, json=payload, timeout=300)  # увеличен таймаут
except requests.RequestException as e:
    print("❌ Не удалось подключиться к API:", e)
    exit(1)

# --- Отладка ответа ---
print("Status code:", response.status_code)
print("Content-Type:", response.headers.get("content-type"))

if response.status_code != 200:
    print("❌ Ошибка: сервер вернул статус", response.status_code)
    if "application/json" in response.headers.get("content-type", ""):
        try:
            print("JSON ошибки:", response.json())
        except Exception as e:
            print("Не удалось распарсить JSON:", e)
            print("Тело ответа:", response.text[:500])
    else:
        print("Тело ответа (не JSON):")
        print(response.text[:500])
    exit(1)

# --- Обработка результата ---
result = response.json()
boxes = result.get("boxes_xyxy", [])
labels = result.get("labels", [])
scores = result.get("scores", [])

print(f"✅ Найдено объектов: {len(boxes)}")

# --- Визуализация ---
draw = ImageDraw.Draw(image)

for box, label, score in zip(boxes, labels, scores):
    x1, y1, x2, y2 = map(int, box)
    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
    draw.text((x1, max(0, y1 - 15)), f"{label}: {score:.2f}", fill="red")

# --- Сохранение ---
image.save(OUTPUT_PATH)
print(f"✅ Результат детекции сохранён: {OUTPUT_PATH}")