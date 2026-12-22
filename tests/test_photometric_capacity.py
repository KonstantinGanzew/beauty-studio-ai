import numpy as np
import pytest

from beautystudio.photometric import render_u8
from scripts.audit_photometric_capacity import reference_field


@pytest.mark.parametrize('module,values', [('dodge_burn', [.25]), ('skin_tone', [.12, -.08])])
def test_reference_oracle_restores_known_gains_and_identity_without_touching_protection(module, values):
    source = np.full((32, 32, 3), [110, 125, 140], np.uint8)
    mask = np.ones((32, 32), bool)
    protected = np.zeros_like(mask)
    fields = np.broadcast_to(np.array(values, np.float32), (32, 32, len(values))).copy()
    target = render_u8(source, fields, module, mask, protected)
    oracle, info = reference_field(source, target, mask, protected, module)
    rendered = render_u8(source, oracle, module, mask, protected)
    # RGB8 chromatic projection preserves source luminance, with <=1 rounding error.
    assert np.abs(rendered.astype(int)-target).max() <= 1
    assert info['reference_used_at_inference']
    identity, _ = reference_field(source, source, mask, protected, module)
    assert not identity.any()
    protected[:, :8] = True
    oracle, _ = reference_field(source, target, mask, protected, module)
    rendered = render_u8(source, oracle, module, mask, protected)
    np.testing.assert_array_equal(rendered[protected], source[protected])


def test_oracle_does_not_infer_values_from_excluded_or_clipped_reference_pixels():
    source = np.full((32, 32, 3), 100, np.uint8)
    target = np.full_like(source, 120)
    mask = np.ones((32, 32), bool)
    protected = np.ones_like(mask)
    fields, details = reference_field(source, target, mask, protected, 'dodge_burn')
    assert not fields.any() and details['valid_pixels'] == 0
    protected[:] = False
    source[:] = 255
    fields, details = reference_field(source, target, mask, protected, 'skin_tone')
    assert not fields.any() and details['valid_pixels'] == 0
    with pytest.raises(ValueError, match='supported grid'):
        reference_field(source, target, mask, protected, 'dodge_burn', stride=4)
