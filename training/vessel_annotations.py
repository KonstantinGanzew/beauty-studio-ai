"""Sparse, non-expert vessel supervision; unknown pixels never become negatives."""
from dataclasses import dataclass
import json

import cv2
import numpy as np
from PIL import Image

from beautystudio.model_store import digest
from .data import local_path


@dataclass
class VesselPatch:
    identifier: str
    source_id: str
    split: str
    rgb: np.ndarray
    labels: np.ndarray
    metadata: dict


def coordinates(value, width, height, minimum):
    if not isinstance(value, list) or not minimum <= len(value) <= 4096:
        raise ValueError('Invalid annotation geometry length.')
    for pair in value:
        if (not isinstance(pair, list) or len(pair) != 2 or any(type(v) is not int for v in pair)
                or not 0 <= pair[0] < width or not 0 <= pair[1] < height):
            raise ValueError('Annotation coordinate outside native crop.')
    return np.array(value, np.int32)


def rasterize(row, shape):
    height, width = shape
    if min(shape) < 32 or max(shape) > 512:
        raise ValueError('Annotation crops must be between 32 and 512 pixels per side.')
    negative, positive = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    for polygon in row['negative_polygons']:
        points = coordinates(polygon, width, height, 3)
        cv2.fillPoly(negative, [points], 1, lineType=cv2.LINE_8)
    for stroke in row['positive_strokes']:
        radius = stroke['radius']
        if type(radius) is not int or not 0 <= radius <= 4:
            raise ValueError('Invalid vessel stroke radius.')
        points = coordinates(stroke['points'], width, height, 1)
        if len(points) > 1:
            cv2.polylines(positive, [points], False, 1, thickness=radius * 2 + 1, lineType=cv2.LINE_8)
        for point in (points[0], points[-1]):
            cv2.circle(positive, tuple(point), radius, 1, -1, lineType=cv2.LINE_8)
    if np.any((negative > 0) & (positive > 0)):
        raise ValueError('Positive/negative annotation conflict in ' + row['id'])
    labels = np.full(shape, 255, np.uint8)
    labels[negative > 0] = 0
    labels[positive > 0] = 1
    if not np.any(labels != 255):
        raise ValueError('Annotation has no supervised pixels.')
    return labels


def load_patches(manifest_path, annotation_path):
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    annotations = json.loads(annotation_path.read_text(encoding='utf-8'))
    if (manifest.get('kind') != 'eye-vessel-source-pilot' or annotations.get('kind') != 'partial-eye-vessel-annotations'
            or annotations.get('format_version') != 1 or annotations.get('expert_verified') is not False
            or annotations.get('unknown_label') != 255 or annotations.get('negative_label') != 0
            or annotations.get('vessel_label') != 1):
        raise ValueError('Expected the explicitly non-expert partial vessel annotation protocol.')
    sources = {row['id']: row for row in manifest['samples']}
    if len(sources) != len(manifest['samples']):
        raise ValueError('Duplicate source ID.')
    hashes, working_hashes, groups = {}, {}, {}
    for source in sources.values():
        for seen, key in ((hashes, source['original_sha256']), (working_hashes, source['image_sha256']),
                          (groups, source['source_group'])):
            if key in seen and seen[key] != source['split']:
                raise ValueError('A source/author group crosses training and validation.')
            seen[key] = source['split']
    result, identifiers, cached = [], set(), {}
    for row in annotations['patches']:
        if row['id'] in identifiers:
            raise ValueError('Duplicate annotation ID.')
        identifiers.add(row['id'])
        source = sources[row['source_id']]
        if (source['split'] not in ('train', 'val') or row['split'] != source['split']
                or row['source_original_sha256'] != source['original_sha256']
                or row['source_image_sha256'] != source['image_sha256']):
            raise ValueError('Annotation source/split mismatch; reserved images cannot enter this pilot.')
        if source['id'] not in cached:
            path = local_path(manifest_path.resolve().parent, source['image'])
            if digest(path) != source['image_sha256']:
                raise ValueError('Working image checksum mismatch.')
            with Image.open(path) as image:
                if image.mode != 'RGB' or image.size != (source['width'], source['height']):
                    raise ValueError('Working image dimensions or color mode mismatch.')
                cached[source['id']] = np.array(image)
        bounds = row['bounds']
        if not isinstance(bounds, list) or len(bounds) != 4 or any(type(v) is not int for v in bounds):
            raise ValueError('Invalid native crop bounds.')
        x0, y0, x1, y1 = bounds
        if not 0 <= x0 < x1 <= source['width'] or not 0 <= y0 < y1 <= source['height']:
            raise ValueError('Native crop escapes source image.')
        rgb = cached[source['id']][y0:y1, x0:x1].copy()
        labels = rasterize(row, rgb.shape[:2])
        result.append(VesselPatch(row['id'], row['source_id'], row['split'], rgb, labels, row))
    if {row.split for row in result} != {'train', 'val'}:
        raise ValueError('Both training and validation source groups are required.')
    return result
