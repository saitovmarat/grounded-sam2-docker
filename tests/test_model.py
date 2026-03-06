import numpy as np
from PIL import Image

from groundingdino.util.inference import load_model, load_image_from_array, predict


model = load_model(
    "./configs/grounding_dino/GroundingDINO_SwinT_OGC.py",
    "./checkpoints/groundingdino_swint_ogc.pth",
    "cuda"
)

image = np.array(Image.open("test.jpg").convert("RGB"))
_, image_tensor = load_image_from_array(image)

boxes, logits, phrases = predict(
    model=model,
    image=image_tensor,
    caption="castle . lake . grass",
    box_threshold=0.3,
    text_threshold=0.25,
    device="cuda"
)

print("Boxes:", boxes)
print("Labels:", phrases)