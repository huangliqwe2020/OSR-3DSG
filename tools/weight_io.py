"""Load the compact, active-branch weight exports distributed with this bundle."""
import argparse
from pathlib import Path
import torch

COMMON = {'student_head','teacher_head','student_object','teacher_object',
          'student_mmg','teacher_mmg','student_obj_mlp','teacher_obj_mlp',
          'student_rel_proj','teacher_rel_proj','student_object_predictor',
          'student_edge_predictor','object_mask_token','edge_mask_token'}
EXTRA = {'dino': {'student_edge_invariant','teacher_edge_invariant',
         'student_object_post','teacher_object_post','edge_proto','teacher_edge_proto',
         'object_proto','teacher_object_proto','edge_center','object_center'},
         'barlow': {'student_barlow_object','student_barlow_edge'}}

def read_export(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') != 'TIP_JE3DSG_active_weights_v1':
        raise ValueError('Expected a compact weight export from this bundle')
    if payload['scheme'] not in EXTRA:
        raise ValueError('Unknown weight scheme')
    return payload

def load_pretrain_weights(module, path_or_payload):
    payload = (read_export(path_or_payload) if isinstance(path_or_payload, (str, Path))
               else path_or_payload)
    expected = 'barlow' if module.cross_view_alignment == 'barlow_twins' else module.cross_view_alignment
    if expected != payload['scheme']:
        raise ValueError('Weight scheme differs from the requested pretrainer')
    active = COMMON | EXTRA[payload['scheme']]
    if any(key.split('.', 1)[0] in active for key in payload['omitted_inactive_keys']):
        raise ValueError('Export incorrectly omits active parameters')
    expected_missing = set(payload['omitted_inactive_keys'])
    if set(module.state_dict()) != set(payload['state_dict']) | expected_missing:
        raise RuntimeError('Model state keys differ from the exported architecture')
    mismatch = module.load_state_dict(payload['state_dict'], strict=False)
    actual_missing = set(mismatch.missing_keys)
    # PyTorch may auto-create absent legacy BatchNorm counters. They belong
    # exclusively to omitted, inactive heads in this compact export.
    optional_counters = {key for key in expected_missing if key.endswith('.num_batches_tracked')}
    if (mismatch.unexpected_keys or not actual_missing <= expected_missing
            or not expected_missing - optional_counters <= actual_missing):
        raise RuntimeError('Architecture mismatch; missing=' + str(mismatch.missing_keys)
                           + '; unexpected=' + str(mismatch.unexpected_keys))
    module._freeze_teacher()
    return dict(scheme=payload['scheme'], epoch=payload['epoch'], iteration=payload['iteration'])

def encoder_state(payload, role='teacher'):
    if role not in ('teacher', 'student'):
        raise ValueError('role must be teacher or student')
    mappings = {role + '_object': 'obj_encoder', role + '_head': 'grounded_rel_head',
                role + '_mmg': 'mmg', role + '_obj_mlp': 'mlp_3d',
                role + '_rel_proj': 'rel_feature_proj'}
    return {target + '.' + key[len(source) + 1:]: value
            for key, value in payload['state_dict'].items()
            for source, target in mappings.items() if key.startswith(source + '.')}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights')
    parser.add_argument('--export-encoder')
    parser.add_argument('--role', choices=('student','teacher'), default='teacher')
    args = parser.parse_args()
    payload = read_export(args.weights)
    print('scheme:', payload['scheme'], 'epoch:', payload['epoch'],
          'iteration:', payload['iteration'], 'active_tensors:', len(payload['state_dict']))
    if args.export_encoder:
        torch.save(encoder_state(payload, args.role), args.export_encoder)
        print('encoder written:', args.export_encoder)
