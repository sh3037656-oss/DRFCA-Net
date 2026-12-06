"""Single-image RGB inference; not the native-satellite benchmark pipeline."""
from pathlib import Path
import argparse, sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from release_api import load_model, get_entry
import numpy as np
from PIL import Image
import torch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    p.add_argument('--model',default='track_h_fca_x4_A');p.add_argument('--weights',default='checkpoints');p.add_argument('--checkpoint');p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--allow-trusted-legacy',action='store_true',help='Only for author-verified, SHA-pinned archival files whose metadata cannot be read with weights_only=True')
    a=p.parse_args();torch.set_num_threads(min(4,torch.get_num_threads()))
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    m=load_model(a.model,a.weights,a.checkpoint,a.device,a.allow_trusted_legacy)
    im=Image.open(a.input).convert('RGB'); x=torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).unsqueeze(0).float()/255
    if min(im.size)<16:p.error('Use an LR image at least 16 pixels in both dimensions')
    with torch.inference_mode(): y=m(x.to(a.device)).cpu()
    if not torch.isfinite(y).all():raise RuntimeError('Non-finite output')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray((y[0].permute(1,2,0).clamp(0,1).numpy()*255).round().astype('uint8')).save(out)
    print(f'{a.model}: {im.size} -> {Image.open(out).size}; {out}')
if __name__=='__main__':main()
