# test_imports.py

def test_import(module_name, alias=None):
    try:
        if alias:
            __import__(module_name)
            globals()[alias] = __import__(module_name)
        else:
            globals()[module_name.split(".")[-1]] = __import__(module_name)
        print(f"✅ {module_name}")
    except Exception as e:
        print(f"❌ {module_name}: {e}")


if __name__ == "__main__":
    print("Проверка импорта зависимостей...\n")

    # PyTorch
    test_import("torch")
    test_import("torchvision")

    # Web & API
    test_import("fastapi")
    test_import("uvicorn")
    test_import("pydantic")

    # Image & array processing
    test_import("PIL", "PIL")
    test_import("numpy")
    test_import("cv2", "cv2")

    # Computer Vision Utils
    test_import("supervision")

    # Custom packages
    test_import("sam2")
    test_import("groundingdino")

    print("\n✅ Проверка завершена.")

    import torch

    print("CUDA available:", torch.cuda.is_available())
    print("Device count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("Current device:", torch.cuda.current_device())
        print("Device name:", torch.cuda.get_device_name(0))