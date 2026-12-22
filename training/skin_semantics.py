"""Research-only intersections of learned defect, skin and hair predictions."""
import numpy as np


VARIANTS = ('detector', 'skin', 'hair', 'skin_hair', 'detail_hair')


def restrictions(probability, skin, body, face, hair):
    arrays = (probability, skin, body, face, hair)
    shape = np.asarray(probability).shape
    if len(shape) != 2 or not all(shape):
        raise ValueError('Expected nonempty two-dimensional probabilities.')
    for array in arrays:
        if (not isinstance(array, np.ndarray) or array.shape != shape
                or not np.issubdtype(array.dtype, np.floating)
                or not np.isfinite(array).all() or array.min() < 0 or array.max() > 1):
            raise ValueError('Expected aligned finite probability arrays in [0,1].')
    selected = probability >= .5
    allowed_skin = skin >= .55
    allowed_hair = hair < .5
    return {'detector': selected, 'skin': selected & allowed_skin,
            'hair': selected & allowed_hair, 'skin_hair': selected & allowed_skin & allowed_hair,
            'detail_hair': selected & (np.maximum(face, body) >= .55) & allowed_hair}


def native_crop(array, origin, size):
    if (array.ndim not in (2, 3) or len(origin) != 2
            or any(type(value) is not int or value < 0 for value in origin)
            or type(size) is not int or size < 1):
        raise ValueError('Expected an array and bounded integer crop coordinates.')
    x, y = origin
    if x + size > array.shape[1] or y + size > array.shape[0]:
        raise ValueError('Crop extends outside the full source.')
    return array[y:y + size, x:x + size].copy()
