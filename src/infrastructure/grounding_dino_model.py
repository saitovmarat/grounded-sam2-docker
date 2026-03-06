import numpy as np
import torch
from torchvision.ops import box_convert
from config.settings import (
    DEVICE, BOX_THRESHOLD, TEXT_THRESHOLD,
    GROUNDING_DINO_CONFIG, GROUNDING_DINO_CHECKPOINT
)
from domain.schemas import DetectionResult

from groundingdino.util.inference import load_image_from_array, predict
from groundingdino.util.inference import load_model


class GroundingDINODetector:
    def __init__(self):
        self.model = load_model(
            GROUNDING_DINO_CONFIG,
            GROUNDING_DINO_CHECKPOINT,
            DEVICE
        )
        self.model = self.model.to(DEVICE)
        self.model.eval()
        

    def detect(self, 
        image_np: np.ndarray, 
        prompt: str | None = None
    ) -> DetectionResult:
        _, image_tensor = load_image_from_array(image_np)
        boxes, logits, labels = predict(
            model=self.model,
            image=image_tensor,
            caption=prompt or "object",
            box_threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            device=DEVICE
        )

        if len(boxes) == 0:
            return DetectionResult(boxes_xyxy=[], labels=[], scores=[])

        h, w = image_np.shape[:2]
        boxes = boxes * torch.tensor([w, h, w, h], device=boxes.device)
        boxes_xyxy = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").cpu().numpy().tolist()
        scores = torch.sigmoid(logits).cpu().numpy().tolist()

        return DetectionResult(boxes_xyxy=boxes_xyxy, labels=labels, scores=scores)
