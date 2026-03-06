from pydantic import BaseModel, Field


class ServerRequest(BaseModel):
    image_b64: str
    prompt: str | None = None
    class Config:
        frozen = True

class DetectionResult(BaseModel):
    boxes_xyxy: list[list[float]]
    labels: list[str]
    scores: list[float]

class SegmentationResult(DetectionResult):
    masks: list[list[list[int]]]