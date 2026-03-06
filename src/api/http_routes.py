from fastapi import APIRouter, Depends
from domain.schemas import ServerRequest, DetectionResult, SegmentationResult
from use_cases.detect_objects import DetectObjectsUseCase
from use_cases.detect_and_segment import DetectAndSegmentUseCase
from use_cases.track import TrackUseCase
from api.dependencies import (
    get_detect_use_case,
    get_detect_segment_use_case,
    get_tracking_use_case
)

router = APIRouter()


@router.post("/detect", response_model=DetectionResult)
async def detect(
    request: ServerRequest,
    use_case: DetectObjectsUseCase = Depends(get_detect_use_case)
):
    return use_case.execute(request)


@router.post("/detect-and-segment", response_model=SegmentationResult)
async def detect_and_segment(
    request: ServerRequest,
    use_case: DetectAndSegmentUseCase = Depends(get_detect_segment_use_case)
):
    return use_case.execute(request)


@router.post("/track", response_model=SegmentationResult)
async def track(
    request: ServerRequest,
    use_case: TrackUseCase = Depends(get_tracking_use_case)
):
    return use_case.execute(request)