import base64
import numpy as np
from PIL import Image
from io import BytesIO
from domain.exceptions import ImageDecodingError


def decode_image(image_b64: str) -> np.ndarray:
    if not isinstance(image_b64, str):
        raise ImageDecodingError(
            f"Expected base64 string, got {type(image_b64).__name__}. "
        )

    try:
        if "," in image_b64:
            _, encoded = image_b64.split(",", 1)
        else:
            encoded = image_b64
        image_data = base64.b64decode(encoded)
        image = Image.open(BytesIO(image_data)).convert("RGB")
        return np.array(image)
    except Exception as e:
        raise ImageDecodingError(f"Failed to decode image: {e}") from e