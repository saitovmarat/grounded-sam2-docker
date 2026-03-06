import os
import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
CONFIGS_DIR = os.path.join(PROJECT_ROOT, "configs")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

SAM2_CHECKPOINT = os.path.join(CHECKPOINTS_DIR, "sam2", "sam2.1_hiera_large.pt")
SAM2_MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"

GROUNDING_DINO_CHECKPOINT = os.path.join(CHECKPOINTS_DIR, "grounding_dino", "groundingdino_swinb_cogcoor.pth")
GROUNDING_DINO_CONFIG = os.path.join(CONFIGS_DIR, "grounding_dino", "GroundingDINO_SwinB_cfg.py")

DETECT_OBJECT = "bridge"
TEXT_PROMPT = DETECT_OBJECT
BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25

FRAMES_TO_SKIP = 40
TARGET_SIZE = (640, 360)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
