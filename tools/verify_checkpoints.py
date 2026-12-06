from pathlib import Path
import argparse,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from release_api import entries, file_sha, load_model
import torch

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--weights',default='checkpoints');ap.add_argument('--smoke',action='store_true');ap.add_argument('--allow-trusted-legacy',action='store_true');a=ap.parse_args();torch.set_num_threads(2);bad=[]
    for r in entries():
        p=Path(a.weights)/r['file'];key=r['id']
        if not p.is_file():
            print('MISSING',key,r['status']);
            if r['status']=='included':bad.append(key)
            continue
        if file_sha(p)!=r['sha256']:print('HASH MISMATCH',key);bad.append(key);continue
        if a.smoke:
            try:
                m=load_model(key,a.weights,allow_trusted_legacy=a.allow_trusted_legacy)
                with torch.inference_mode():y=m(torch.rand(1,3,20,20))
                assert y.shape==(1,3,20*r['scale'],20*r['scale']) and torch.isfinite(y).all()
            except Exception as e:print('LOAD ERROR',key,repr(e));bad.append(key);continue
        print('PASS',key,'strict finite inference' if a.smoke else 'SHA256')
    return int(bool(bad))
if __name__=='__main__':sys.exit(main())
