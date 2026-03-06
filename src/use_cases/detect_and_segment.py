from domain.schemas import ServerRequest, SegmentationResult
from domain.exceptions import InferenceError
from infrastructure.image_decoder import decode_image


class DetectAndSegmentUseCase:
    def __init__(self, detector, segmenter):
        self.detector = detector
        self.segmenter = segmenter

    def execute(self, request: ServerRequest) -> SegmentationResult:
        try:
            image_np = decode_image(request.image_b64)
            detection = self.detector.detect(image_np, request.prompt)
            if not detection.boxes_xyxy:
                return SegmentationResult(
                    masks=[], 
                    boxes_xyxy=[],
                    labels=[],
                    scores=[] 
                )
            masks = self.segmenter.segment(image_np, detection.boxes_xyxy)

            return SegmentationResult(
                masks=masks,
                boxes_xyxy=detection.boxes_xyxy,
                labels=detection.labels,
                scores=detection.scores
            )
        except Exception as e:
            raise InferenceError(f"Segmentation failed: {e}") from e