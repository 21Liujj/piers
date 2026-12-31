"""Isolated R53 primitives and preflight. No optimizer update or Area5 inference."""
from pathlib import Path
import sys, json, hashlib, argparse
HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
EFF = R/'third_party/effective_omnisam'
DATA = R.parent/'data_extra/R53_SPAN8'
CKPT = R.parent/'piers-main/runs/INDOOR-FOLD1-20261109/train/indoor_lora_last.pth'
SHA = 'b3bfc7f54181e62dcababce9cc47709adbc655d9ae423b85e3d37e717749ac02'
sys.path[:0] = list(map(str,[R/'scripts/piers',R/'scripts/paper',EFF/'sam',EFF,R/'src',
                            R/'experiments/paper20261109/runtime',R.parent/'piers18-lib']))
import torch
from torch.nn import functional as F
import indoor_lora_train as tr
tr.REPO, tr.EFF, tr.DATA_ROOT = R, EFF, str(DATA)
tr.CKPT = str(CKPT)

def weights():
    count = torch.tensor(json.loads((HERE/'data.json').read_text())['counts']['fit'], dtype=torch.float64)
    assert count.shape == (8,) and count.min()>0
    return (count.sum()/(8*count)).sqrt().clamp(.5,3).float()

def loss(logits, labels, w=None):
    """Mean of per-window means, zero on fully ignored windows. w placed on logits.device."""
    x = logits.float()
    ce = F.cross_entropy(x, labels, weight=w, ignore_index=255, reduction='none')
    ok = labels.ne(255)
    m = ok.float() if w is None else w[labels.masked_fill(~ok,0)]*ok
    return (ce.flatten(1).sum(1)/m.flatten(1).sum(1).clamp_min(1e-8)).mean()

def confusion(y, pred):
    keep = y!=255
    return torch.bincount(8*y[keep].long()+pred[keep].long(), minlength=64).view(8,8)

def init(device='cpu'):
    assert hashlib.sha256(CKPT.read_bytes()).hexdigest()==SHA
    m = tr.build_model(num_classes=8,device='cpu',ckpt=str(CKPT))
    d = torch.load(CKPT,map_location='cpu',weights_only=True)['model']
    st = m.state_dict()
    assert set(d)==set(st), (len(d),len(st),list(set(d)^set(st))[:5])
    assert all(torch.equal(st[k],v) for k,v in d.items())
    assert any(k.startswith('decoder.') and tuple(v.shape)==(8,256,1,1) for k,v in st.items())
    m.to(device)
    l,h,f = tr.split_trainable(m)
    assert l and h and f>0 and all(k.startswith('decoder.') for k,_ in h)
    assert all(p.ndim==2 and 4 in p.shape for k,p in l)
    assert sum(p.requires_grad for p in m.parameters())==len(l)+len(h)
    print('checkpoint_equal',len(st),'LoRA',len(l),'decoder',len(h),'frozen_elements',f, flush=True)
    return m,l,h

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu-smoke', action='store_true')
    a=parser.parse_args()
    torch.set_num_threads(4)
    tr.set_seed(1234)
    w=weights()
    print('fit weights',w.tolist(),flush=True)
    assert w[4]==w[7]==3 and .5<=w.min() and w.max()<=3
    x=torch.randn(2,8,3,4,requires_grad=True)
    y=torch.randint(0,8,(2,3,4))
    y[0,0,0]=255
    y[1]=255
    for wi in (w,None):
        z=loss(x,y,wi)
        assert torch.allclose(z,F.cross_entropy(x[:1],y[:1],weight=wi,ignore_index=255)/2)
        z.backward()
        assert x.grad[1].abs().sum()==0 and torch.isfinite(x.grad).all()
        x.grad=None
    mat=confusion(torch.tensor([255,1,1,7]),torch.tensor([0,3,3,4]))
    assert mat.sum()==3 and mat[1,3]==2 and mat[7,4]==1
    cams=set()
    for k,n in [('fit',832),('calib',104),('val',104),('heldout',373)]:
        ds=tr.build_stanford_loader(k+'.txt')
        now={e.split('_')[1] for e in ds.names}
        assert len(ds)==len(now)==n and cams.isdisjoint(now)
        cams.update(now)
        if k=='fit':
            img,lab=ds[0][:2]
            assert img.shape==(18,3,512,512) and lab.shape==(18,512,512)
    print('loader, split, CE, confusion PASS',flush=True)
    m,l,h=init('cuda' if a.gpu_smoke else 'cpu')
    if a.gpu_smoke:
        print(torch.cuda.get_device_name(0),flush=True)
        m.train()
        m.memory_bank._init_output_dict_source()
        pred=tr.forward_pred(m,0,img[:1].cuda().contiguous())
        assert pred.shape==(1,8,512,512) and torch.isfinite(pred).all()
        plain=loss(pred,lab[:1].cuda())
        weighted=loss(pred,lab[:1].cuda(),w.cuda())
        assert torch.isfinite(plain+weighted)
        weighted.backward()
        for named in (l,h):
            grads=[p.grad for _,p in named if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum()>0 for g in grads)
        assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
        print('one fit window GPU forward/backward PASS',float(plain.detach()),float(weighted.detach()))
    print('PASS, zero optimizer steps',flush=True)
if __name__=='__main__':
    main()
