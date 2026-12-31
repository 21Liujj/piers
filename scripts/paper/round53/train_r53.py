"""R53 trainer. Default: one effective batch backward only, no updates or files."""
from preflight import R, DATA, SHA, HERE, tr, init, loss, weights
from pathlib import Path
import argparse, torch, time, json, hashlib, os, shutil, math, re

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=['A','B'],required=True)
    p.add_argument('--run',default='dry')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--until',type=int,choices=[0,200,400],default=0,help='400 requires the 200-step checkpoint')
    a=p.parse_args()
    assert re.fullmatch(r'[a-zA-Z0-9_-]+',a.run) and 0<=a.workers<=12
    assert not a.until or a.run!='dry'
    root=R/'runs'/'r53'/a.run/a.arm
    base=200 if a.until==400 else 0
    end=a.until or 1
    if a.until:
        root.mkdir(exist_ok=True,parents=True)
        assert not (root/f'step{end}.pt').exists()
        assert shutil.disk_usage(root).free>4*2**30
    torch.set_num_threads(2)
    tr.set_seed(1234)
    torch.backends.cudnn.benchmark=False
    ds=tr.build_stanford_loader('fit.txt')
    assert len(ds)==832
    g=torch.Generator().manual_seed(1234)
    order=(torch.randperm(832,generator=g).tolist()+torch.randperm(832,generator=g).tolist())[:1600]
    names=[ds.names[i] for i in order]
    cfg=dict(seed=1234,stage1=SHA,arm=a.arm,weights=weights().tolist() if a.arm=='B' else None,
             trainer=sha(Path(__file__)),helper=sha(HERE/'preflight.py'),data=sha(HERE/'data.json'),
             order=hashlib.sha256(json.dumps(names).encode()).hexdigest(),total=400,accum=4)
    print(json.dumps(cfg),flush=True)
    kwargs=dict(num_workers=a.workers,pin_memory=True,generator=torch.Generator().manual_seed(1234))
    if a.workers: kwargs.update(multiprocessing_context='spawn',prefetch_factor=2)
    loader=torch.utils.data.DataLoader(ds,batch_size=1,sampler=order[base*4:end*4],**kwargs)
    m,l,h=init('cuda')
    frozen={k:t.detach().cpu().clone() for k,t in m.named_parameters() if not t.requires_grad}
    params=[t for _,t in l+h]
    opt=torch.optim.AdamW([dict(params=[t for _,t in l],lr=2e-6),
                           dict(params=[t for _,t in h],lr=2e-5)],weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=400)
    if base:
        f=root/'step200.pt'
        assert sha(f)==(root/'step200.sha256').read_text().strip()
        ck=torch.load(f,map_location='cpu',weights_only=True)
        assert ck['step']==200 and ck['cfg']==cfg
        m.load_state_dict(ck['model'],strict=True)
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        torch.set_rng_state(ck['cpu_rng'])
        torch.cuda.set_rng_state(ck['gpu_rng'])
        del ck
    def verify():
        for name,t in m.named_parameters():
            if name in frozen:
                assert not t.requires_grad and t.grad is None and torch.equal(frozen[name],t.detach().cpu()),name
            else:
                assert torch.isfinite(t).all(),name
    verify()
    w=weights().cuda() if a.arm=='B' else None
    m.train()
    opt.zero_grad(set_to_none=True)
    start=time.monotonic()
    data=iter(loader)
    for step in range(base+1,end+1):
        wait=0.
        running=0.
        tic=time.monotonic()
        for micro in range(4):
            t=time.monotonic()
            batch=next(data)
            wait+=time.monotonic()-t
            assert batch[3][0]==names[(step-1)*4+micro]
            img,lab=[x[0].cuda(non_blocking=True) for x in batch[:2]]
            assert img.shape==(18,3,512,512) and lab.shape==(18,512,512)
            m.memory_bank._init_output_dict_source()
            losses=[]
            for j in range(18):
                pred=tr.forward_pred(m,0,img[j:j+1].contiguous())
                ce=loss(pred,lab[j:j+1],w)
                losses.append(torch.where(torch.isfinite(pred).all(),ce,torch.full_like(ce,float('nan'))))
            avg=torch.stack(losses).mean()/4
            if not torch.isfinite(avg): raise FloatingPointError((step,micro))
            avg.backward()
            running+=avg.detach().item()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        assert any(t.grad is not None for _,t in l) and any(t.grad is not None for _,t in h)
        lr=list(sched.get_last_lr())
        if a.until:
            opt.step()
            sched.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(json.dumps(dict(step=step,updates=step if a.until else 0,loss=running,
                  grad=float(norm),lr=lr,s=time.monotonic()-tic,data_wait=wait,
                  elapsed=time.monotonic()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30)),flush=True)
    verify()
    if not a.until:
        print('DRY PASS: 4 x 18 windows, zero optimizer steps')
        return
    assert sched.last_epoch==end
    dest=root/f'step{end}.pt'
    tmp=dest.with_suffix('.partial.'+str(os.getpid()))
    with tmp.open('xb') as f:
        torch.save(dict(model=m.state_dict(),step=end,optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                   cfg=cfg,order=names,cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()),f)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp,dest)
    tmp.unlink()
    with dest.with_suffix('.sha256').open('x') as f:f.write(sha(dest)+'\n')
    print('SAVED',dest,flush=True)
if __name__=='__main__': main()
