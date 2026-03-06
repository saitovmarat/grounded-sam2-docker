import os
import base64
import requests
import numpy as np
from PIL import Image
from io import BytesIO
import time
import glob


FRAMES_DIR = os.path.join(os.path.dirname(__file__), "../test_files/frames")
PROMPT = "bridge"
API_URL = "http://localhost:8000/detect-and-segment"

# Получаем список всех .jpg файлов (регистронезависимо)
image_paths = sorted(glob.glob(os.path.join(FRAMES_DIR, "*.jpg")) +
                     glob.glob(os.path.join(FRAMES_DIR, "*.JPG")))

if not image_paths:
    print(f"❌ Нет .jpg изображений в папке: {FRAMES_DIR}")
    exit(1)

print(f"🔍 Найдено {len(image_paths)} изображений. Начинаем обработку...\n")

total_time = 0.0
processed_count = 0

for i, image_path in enumerate(image_paths):
    try:
        orig_image = Image.open(image_path).convert("RGB")
        orig_image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

        buffer = BytesIO()
        orig_image.save(buffer, format="JPEG", quality=95)
        image_bytes = buffer.getvalue()
        encoded = base64.b64encode(image_bytes).decode("utf-8")
        image_b64 = f"image/jpeg;base64,{encoded}"

        payload = {"image_b64": image_b64, "prompt": PROMPT}

        start_time = time.time()
        response = requests.post(API_URL, json=payload, timeout=300)
        elapsed = time.time() - start_time

        if response.status_code != 200:
            print(f"❌ Ошибка на изображении {os.path.basename(image_path)}: статус {response.status_code}")
            continue


        total_time += elapsed
        processed_count += 1

        avg_fps = processed_count / total_time if total_time > 0 else 0
        current_fps = 1.0 / elapsed if elapsed > 0 else 0

        print(f"[{i+1}/{len(image_paths)}] {os.path.basename(image_path)} "
              f"| Текущий FPS: {current_fps:.2f} | Средний FPS: {avg_fps:.2f}")

    except Exception as e:
        print(f"⚠️ Пропущено изображение {os.path.basename(image_path)}: {e}")
        continue

if processed_count > 0:
    avg_fps = processed_count / total_time
    print(f"\n✅ Обработано {processed_count} изображений за {total_time:.2f} секунд")
    print(f"📊 Средний FPS: {avg_fps:.2f}")
else:
    print("❌ Ни одно изображение не было успешно обработано.")