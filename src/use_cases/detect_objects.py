from domain.schemas import ServerRequest, DetectionResult
from domain.exceptions import InferenceError
from infrastructure.image_decoder import decode_image


class DetectObjectsUseCase:
    def __init__(self, detector):
        self.detector = detector

    def execute(self, request: ServerRequest) -> DetectionResult:
        try:
            image_np = decode_image(request.image_b64)
            return self.detector.detect(image_np, request.prompt)
        except Exception as e:
            raise InferenceError(f"Detection failed: {e}")