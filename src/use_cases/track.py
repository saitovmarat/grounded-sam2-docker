from domain.schemas import ServerRequest, DetectionResult, SegmentationResult
from domain.exceptions import InferenceError
from infrastructure.image_decoder import decode_image
from config.settings import FRAMES_TO_SKIP
import torch
import time
from functools import wraps


def timing(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"[TIMING] Функция {func.__name__} выполнена за {end - start:.2f} секунд")
        return result
    return wrapper


class TrackUseCase:
    @timing
    def __init__(self, detector, tracker):
        self.detector = detector
        self.tracker = tracker
        self.tracking_initialized = False
        self.inference_state = None
        self.frame_counter = 0
        self.object_ids = []
        self.detection_results = None

        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
            torch.set_float32_matmul_precision('high')
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    @timing
    def _reset_state(self, image_np):
        self.inference_state = self.tracker.init_state()
        h, w = image_np.shape[:2]
        self.inference_state["video_height"] = h
        self.inference_state["video_width"] = w
        self.tracking_initialized = False
        self.object_ids = []
        self.detection_results = None

    @timing
    def _initialize_tracking(self, image_np, frame_idx, prompt):
        detection = self.detector.detect(image_np, prompt)
        boxes_xyxy = detection.boxes_xyxy
        labels = detection.labels
        scores = detection.scores
        self.detection_results = detection

        if not boxes_xyxy:
            self.tracking_initialized = False
            return False

        self.object_ids = list(range(len(boxes_xyxy)))
        self.detection_scores = scores

        print(f"[DEBUG] Найдено объектов: {len(self.object_ids)}")
        for i, (label, score) in enumerate(zip(labels, scores)):
            print(f"  → Объект {i}: '{label}' (уверенность: {score:.3f})")

        for obj_id, box in zip(self.object_ids, boxes_xyxy):
            self.tracker.add_new_points_or_box(
                inference_state=self.inference_state,
                obj_id=obj_id,
                box=box,
                frame_idx=frame_idx,
            )
        self.tracking_initialized = True
        return True

    @timing
    def execute(self, request: ServerRequest) -> SegmentationResult:
        try:
            image_np = decode_image(request.image_b64)

            if self.inference_state is None:
                self._reset_state(image_np)

            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    start = time.time()
                    current_frame_idx = self.tracker.add_new_frame(self.inference_state, image_np)
                    end = time.time()
                    print(f"{end - start:.2f} секунд, - add_new_frame time")
                    masks = []

                    if not self.tracking_initialized:
                        track_init_succeeded = self._initialize_tracking(image_np, current_frame_idx, request.prompt)
                        if not track_init_succeeded:
                            self.frame_counter += 1
                            return SegmentationResult(
                                boxes_xyxy=self.detection_results.boxes_xyxy,
                                labels=self.detection_results.labels,
                                scores=self.detection_results.scores,
                                masks=masks
                            )

                    if self.frame_counter > 0 and self.frame_counter % FRAMES_TO_SKIP == 0:
                        print("[INFO] Повторная детекция для обновления трекинга...")
                        self._reset_state(image_np)
                        start = time.time()
                        current_frame_idx = self.tracker.add_new_frame(self.inference_state, image_np)
                        end = time.time()
                        print(f"{end - start:.2f} секунд, - add_new_frame time")

                        track_init_succeeded = self._initialize_tracking(image_np, current_frame_idx, request.prompt)
                        if not track_init_succeeded:
                            self.frame_counter += 1
                            return SegmentationResult(
                                boxes_xyxy=self.detection_results.boxes_xyxy,
                                labels=self.detection_results.labels,
                                scores=self.detection_results.scores,
                                masks=masks
                            )

                    if self.frame_counter % 10 == 0:
                        start = time.time()
                        _, out_obj_ids, out_masks = self.tracker.infer_single_frame(
                            self.inference_state, current_frame_idx
                        )
                        end = time.time()
                        print(f"{end - start:.2f} секунд, - infer_single_frame time")

                        if out_masks is not None:
                            masks_np = (out_masks > 0.0).squeeze(1).cpu().numpy().astype(int)
                            masks = masks_np.tolist()

            self.frame_counter += 1
            return SegmentationResult(
                boxes_xyxy=self.detection_results.boxes_xyxy,
                labels=self.detection_results.labels,
                scores=self.detection_results.scores,
                masks=masks
            )

        except Exception as e:
            raise InferenceError(f"Tracking failed: {e}")