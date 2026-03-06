from infrastructure.grounding_dino_model import GroundingDINODetector
from infrastructure.sam2_model import SAM2Segmenter
from use_cases.detect_objects import DetectObjectsUseCase
from use_cases.detect_and_segment import DetectAndSegmentUseCase
from use_cases.track import TrackUseCase
from config.settings import (
    SAM2_CHECKPOINT, SAM2_MODEL_CONFIG, DEVICE, FRAMES_TO_SKIP
)
from sam2.build_sam import build_sam2_video_predictor


_detector = None
_segmenter = None
_tracker = None

_det_use_case = None
_det_seg_use_case = None
_tracking_use_case = None


def get_detector():
    global _detector
    if _detector is None:
        _detector = GroundingDINODetector()
    return _detector

def get_segmenter():
    global _segmenter
    if _segmenter is None:
        _segmenter = SAM2Segmenter()
    return _segmenter

def get_tracker():
    global _tracker
    if _tracker is None:
        _tracker = build_sam2_video_predictor(
            config_file=SAM2_MODEL_CONFIG,
            ckpt_path=SAM2_CHECKPOINT,
            device=DEVICE,
            vos_optimized=False, # with True should be faster, need to test
            apply_postprocessing=True
        )
        # _tracker = _tracker.half()
    return _tracker

def get_detect_use_case():
    global _det_use_case
    if _det_use_case is None:
        _det_use_case = DetectObjectsUseCase(
            detector=get_detector()
        )
    return _det_use_case

def get_detect_segment_use_case():
    global _det_seg_use_case
    if _det_seg_use_case is None:
        _det_seg_use_case = DetectAndSegmentUseCase(
            detector=get_detector(),
            segmenter=get_segmenter()
        )
    return _det_seg_use_case

def get_tracking_use_case():
    global _tracking_use_case
    if _tracking_use_case is None:
        _tracking_use_case = TrackUseCase(
            detector=get_detector(),
            tracker=get_tracker()
        )
    return _tracking_use_case