"""Freeze two correction rules and preservation checks before looking at edited outputs."""
import json

from beautystudio.model_store import ROOT, digest


def prepare():
    source_path = ROOT / 'data/examples/intrinsic-stable-plan-v1.json'
    source = json.loads(source_path.read_text(encoding='utf-8'))
    report_path = ROOT / '.artifacts/marigold-stable-controls-v1/report.json'
    previous = json.loads(report_path.read_text(encoding='utf-8'))
    if not previous['completed'] or previous['plan_sha256'] != digest(source_path):
        raise ValueError('Previous neural component study is incomplete or changed.')
    plan = {'protocol': 'intrinsic-dodge-correction-v1', 'source_plan_sha256': digest(source_path),
            'components_report_sha256': digest(report_path), 'samples': source['samples'],
            'methods': ['fixed', 'adaptive'], 'methods_selected_before_correction': True,
            'components': 'Previously computed median of seeds 42/43/44; per-input SHA checked.',
            'geometry': 'Independently predict MediaPipe 3D geometry from each current input; no target image is provided.',
            'fit': {'basis': 'second-order polynomial of learned surface normals in log2 shading',
                    'ridge': .001, 'huber_threshold_ev': .12, 'iterations': 8, 'max_fit_samples': 8192},
            'correction': {'fixed_dead_zone_ev': .12, 'adaptive_mad_factor': 2.5,
                           'residual_gain': .5, 'max_ev': .25, 'field_grid': 32,
                           'inward_taper_pixels': 12, 'strength': 1.0},
            'gates': {'each_shadow_region_error_reduction_min': .1,
                      'each_identity_editable_mean_change_max_rgb8': .5,
                      'each_unchanged_skin_mean_change_max_rgb8': .5,
                      'each_color_control_region_mean_change_max_rgb8': .5,
                      'outside_and_protected_max_error': 0},
            'target_definition': {'identity': 'unchanged input', 'neutral-shadow': 'paired pre-intervention image',
                                  'red-chroma': 'unchanged red-chroma input; Dodge & Burn must not chase color defects'},
            'reference_and_intervention_map_available_to_predictor': False,
            'training_performed': False, 'new_independent_portraits': 0,
            'production_enabled': False, 'professional_quality_claim_allowed': False}
    output = ROOT / 'data/examples/intrinsic-dodge-plan-v1.json'
    with output.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({'plan_sha256': digest(output), 'methods': plan['methods']}))


if __name__ == '__main__':
    prepare()
