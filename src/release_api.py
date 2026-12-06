"""Convenience loader for the preserved, scale-specific DRFCA-Net implementations.
No architecture edits. SHA256 is checked before checkpoint deserialization.
"""
import hashlib, importlib, json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'checkpoints' / 'manifest.json'

def entries():
    return json.loads(MANIFEST.read_text(encoding='utf-8'))

def file_sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def get_entry(model_id):
    matches = [r for r in entries() if r['id'] == model_id]
    if len(matches) != 1:
        raise ValueError(f'Unknown model ID {model_id!r}; see checkpoints/manifest.json')
    return matches[0]

def make_model(scale, kind='fca', variant=''):
    if scale not in (2, 3, 4) or kind not in ('fca', 'base'):
        raise ValueError('Supported scales: 2, 3, 4; kinds: fca, base')
    suffix = '_v1' if scale == 4 else f'_x{scale}_v1'
    module = importlib.import_module(('gdrnet_fca_model' if kind == 'fca' else 'gdrnet_r_model') + suffix)
    model = (module.GDRNetFCA if kind == 'fca' else module.GDRNetR)(scale=scale)
    if variant:
        if scale != 4 or kind != 'fca':
            raise ValueError('Archived ablations are x4 FCA only')
        from GDRNet_FCA_ABLATION_V2_PATCH import attach_ablation
        attach_ablation(model, variant)
    return model

def state_any(obj):
    if isinstance(obj, dict):
        for k in ('model_state_dict','state_dict','model','net','params','params_ema','weights'):
            v=obj.get(k)
            if isinstance(v,dict) and v and all(isinstance(y,torch.Tensor) for y in v.values()):
                return v
        if obj and all(isinstance(k,str) and isinstance(v,torch.Tensor) for k,v in obj.items()):
            return obj
    raise ValueError('No complete tensor state dictionary')

def load_model(model_id, weight_root=None, checkpoint=None, device='cpu', allow_trusted_legacy=False):
    row = get_entry(model_id)
    p=Path(checkpoint) if checkpoint else Path(weight_root or ROOT/'checkpoints')/row['file']
    if not p.is_file():
        raise FileNotFoundError(f'{p}; retrieve the original checkpoint listed in manifest.json')
    if file_sha(p)!=row['sha256']:
        raise ValueError(f'Checkpoint SHA256 mismatch: {p}')
    try:
        obj=torch.load(p,map_location='cpu',weights_only=True)
    except Exception as e:
        if not allow_trusted_legacy:
            raise RuntimeError('Legacy checkpoint metadata blocked by safe loader. Use only the exact trusted archival file and explicitly pass allow_trusted_legacy=True if necessary.') from e
        obj=torch.load(p,map_location='cpu',weights_only=False)
    sd=state_any(obj)
    for prefix in ('module.','_orig_mod.'):
        if all(k.startswith(prefix) for k in sd):sd={k[len(prefix):]:v for k,v in sd.items()}
    model=make_model(row['scale'],row['kind'],row['variant'])
    model.load_state_dict(sd,strict=True)
    return model.to(device=device,dtype=torch.float32).eval()
