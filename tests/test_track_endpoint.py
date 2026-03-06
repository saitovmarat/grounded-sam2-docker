import os
import base64
import requests
import numpy as np
from PIL import Image
from io import BytesIO
import cv2
import time
from collections import deque


INPUT_DIR = os.path.join(os.path.dirname(__file__), "data", "bridges")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output_videos", "bridges")
PROMPT = "bridge"
API_URL = "http://localhost:8000/track"
FPS_VIDEO = 10
TARGET_SIZE = (640, 360)  # (ширина, высота)

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

os.makedirs(OUTPUT_DIR, exist_ok=True)

def process_video(input_path: str, output_path: str):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"❌ Не удалось открыть видео: {input_path}")
        return

    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"\n🎬 Обработка: {os.path.basename(input_path)}")
    print(f"   Размер: {orig_width}x{orig_height} | FPS: {orig_fps:.2f} | Кадров: {total_frames}")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, FPS_VIDEO, (orig_width, orig_height))
    if not video_writer.isOpened():
        print(f"❌ Не удалось создать VideoWriter для: {output_path}")
        cap.release()
        return

    total_time = 0.0
    processed_count = 0
    frame_idx = 0
    last_durations = deque(maxlen=10)

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            orig_image = Image.fromarray(frame_rgb)
            orig_np = np.array(orig_image)

            resized_image = orig_image.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
            buffer = BytesIO()
            resized_image.save(buffer, format="JPEG", quality=90)
            image_bytes = buffer.getvalue()
            encoded = base64.b64encode(image_bytes).decode("utf-8")
            image_b64 = f"image/jpeg;base64,{encoded}"

            payload = {"image_b64": image_b64, "prompt": PROMPT}

            start_time = time.time()
            try:
                response = requests.post(API_URL, json=payload, timeout=300)
            except requests.RequestException as e:
                print(f"⚠️ Ошибка запроса на кадре {frame_idx} видео {os.path.basename(input_path)}: {e}")
                video_writer.write(frame_bgr)
                frame_idx += 1
                continue

            elapsed = time.time() - start_time
            last_durations.append(elapsed)

            if response.status_code != 200:
                print(f"❌ Ошибка API на кадре {frame_idx} видео {os.path.basename(input_path)}: статус {response.status_code}")
                video_writer.write(frame_bgr)
                frame_idx += 1
                continue

            result = response.json()
            masks = result.get("yolo_masks", [])

            overlay = orig_np.copy()
            mask_color = np.array([0, 255, 0], dtype=np.uint8)
            alpha = 0.5

            if masks:
                masks_np = np.array(masks, dtype=np.uint8)
                for mask_res in masks_np:
                    mask_orig = cv2.resize(
                        mask_res,
                        (orig_width, orig_height),
                        interpolation=cv2.INTER_NEAREST
                    ).astype(bool)

                    colored_mask = np.zeros_like(orig_np)
                    colored_mask[mask_orig] = mask_color

                    overlay = np.where(
                        mask_orig[:, :, None],
                        (1 - alpha) * orig_np + alpha * colored_mask,
                        overlay
                    ).astype(np.uint8)

            frame_bgr_out = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
            video_writer.write(frame_bgr_out)

            total_time += elapsed
            processed_count += 1
            current_fps = 1.0 / elapsed if elapsed > 0 else 0

            if last_durations:
                avg_recent_fps = len(last_durations) / sum(last_durations)
            else:
                avg_recent_fps = 0.0

            print(f"  [{frame_idx + 1}/{total_frames}] Кадр {frame_idx} "
                  f"| FPS: {current_fps:.2f} | Avg FPS: {avg_recent_fps:.2f}", end="\r")

            frame_idx += 1
            if frame_idx == 200:
                break

        print()

    finally:
        cap.release()
        video_writer.release()

    if processed_count > 0:
        avg_fps = processed_count / total_time
        print(f"✅ Завершено: {os.path.basename(input_path)} → Средний FPS: {avg_fps:.2f}")
    else:
        print(f"⚠️  Не обработано ни одного кадра в: {os.path.basename(input_path)}")


def main():
    if not os.path.exists(INPUT_DIR):
        print(f"❌ Папка с исходными видео не найдена: {INPUT_DIR}")
        return

    video_files = [
        f for f in os.listdir(INPUT_DIR)
        if os.path.isfile(os.path.join(INPUT_DIR, f))
        and os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS
    ]

    if not video_files:
        print(f"⚠️  В папке {INPUT_DIR} не найдено видеофайлов с расширениями: {VIDEO_EXTENSIONS}")
        return

    print(f"📁 Найдено {len(video_files)} видеофайлов для обработки.")

    for video_file in sorted(video_files):
        input_path = os.path.join(INPUT_DIR, video_file)
        # Сохраняем с тем же именем, но в output_dir
        output_path = os.path.join(OUTPUT_DIR, video_file)
        process_video(input_path, output_path)

    print(f"\n🎉 Все видео обработаны. Результаты сохранены в: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()