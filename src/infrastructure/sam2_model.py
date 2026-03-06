import os
import sys
import torch
import numpy as np
from config.settings import SAM2_CHECKPOINT, SAM2_MODEL_CONFIG, DEVICE

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


class SAM2Segmenter:
    def __init__(self):
        sam_model = build_sam2(
            config_file=SAM2_MODEL_CONFIG,
            ckpt_path=SAM2_CHECKPOINT,
            device=DEVICE,
            weights_only=True
        )
        self.predictor = SAM2ImagePredictor(sam_model=sam_model)
        self.predictor.model.to(DEVICE)

    def segment(self, image_np: np.ndarray, boxes_xyxy: list[list[float]]) -> list[list[list[int]]]:
        if not boxes_xyxy:
            return []

        self.predictor.set_image(image_np)

        boxes_array = np.array(boxes_xyxy, dtype=np.float32)
        masks, _, _ = self.predictor.predict(
            box=boxes_array,
            multimask_output=False,
            return_logits=False
        )

        masks_list = []
        for mask in masks:
            mask = np.squeeze(mask)
            binary_mask = mask.astype(np.uint8).tolist()
            masks_list.append(binary_mask)

        return masks_list


