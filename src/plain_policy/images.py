"""One uint8 resize path for converted videos and live simulator images."""
import numpy as np
from PIL import Image


def resize_rgb(image,size):
    image=np.asarray(image)
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3:
        raise ValueError('expected uint8 HWC RGB')
    if image.shape[:2]==(size,size):return np.ascontiguousarray(image)
    return np.array(Image.fromarray(np.ascontiguousarray(image)).resize((size,size),Image.Resampling.BILINEAR))
