import json

import numpy as np
import pytest

from beautystudio.model_store import digest
from training.compact_donors import CompactDonors, decode, encode


def inputs(seed, count, radius):
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:48, :48]
    support = (yy - 24) ** 2 + (xx - 24) ** 2 <= radius ** 2
    base = np.zeros((9, 48, 48), np.uint8)
    base[:3] = rng.integers(0, 256, (3, 48, 48), dtype=np.uint8)
    base[:3, support] = 0
    base[3:6] = base[:3]
    base[6] = support * 255
    base[7] = ~support * 255
    result = np.broadcast_to(base, (count, 9, 48, 48)).copy()
    result[:, 3:6, support] = rng.integers(0, 256, (count, 3, int(support.sum())), dtype=np.uint8)
    result[:, 8] = rng.integers(0, 2, (count, 48, 48), dtype=np.uint8) * 255
    return result


def test_full_byte_roundtrip_with_varying_support_and_known_masks():
    for radius in (3, 6, 12):
        original = inputs(radius, 9, radius)
        base, pixels, known = encode(original)
        assert np.array_equal(decode(base, pixels, known), original)
        assert base.nbytes + pixels.nbytes + known.nbytes < original.nbytes / 2


def test_incompatible_inputs_cannot_be_silently_discarded():
    original = inputs(4, 3, 3)
    original[1, 0, 0, 0] ^= 1
    with pytest.raises(ValueError):
        encode(original)
    original = inputs(4, 3, 3)
    original[1, 3, 0, 0] ^= 1
    with pytest.raises(ValueError):
        encode(original)
    original = inputs(4, 3, 3)
    original[0, 8, 0, 0] = 8
    with pytest.raises(ValueError):
        encode(original)


def test_global_slices_random_indices_and_scalar_access_are_exact_and_isolated(tmp_path):
    groups = [inputs(7, 5, 3), inputs(8, 7, 12)]
    bases, pixels, known, records, start, offset = [], [], [], [], 0, 0
    for values in groups:
        a, b, c = encode(values)
        bases.append(a.ravel())
        pixels.append(b.ravel())
        known.append(c.ravel())
        records.append({'start': start, 'count': len(values), 'pixels_start': offset, 'support_pixels': b.shape[2]})
        start += len(values)
        offset += b.size
    manifest = {'groups': records, 'inputs_shape': [start, 9, 48, 48]}
    for name, arrays in (('bases', bases), ('pixels', pixels), ('known', known)):
        np.concatenate(arrays).tofile(tmp_path / (name + '.bin'))
        manifest[name + '_sha256'] = digest(tmp_path / (name + '.bin'))
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    packed = CompactDonors(tmp_path)
    expected = np.concatenate(groups)
    for key in (0, -1, slice(2, 9), slice(None, None, -1), np.array([8, 2, 8, 11, 0])):
        assert np.array_equal(packed[key], expected[key])
    altered = packed[0]
    altered[:] = 0
    assert np.array_equal(packed[0], expected[0])
    assert packed[:0].shape == (0, 9, 48, 48)
    with pytest.raises(IndexError):
        packed[len(packed)]
    with (tmp_path / 'known.bin').open('r+b') as stream:
        stream.write(b'X')
    with pytest.raises(ValueError):
        CompactDonors(tmp_path)
