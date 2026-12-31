"""R53 SPAN8 staging and audit. Never writes to the historical dataset."""
from pathlib import Path
import io, json, numpy as np, subprocess, hashlib, time, os, concurrent.futures as cf, sys, collections, threading
from PIL import Image
ROOT=Path('/root/autodl-tmp/piers-research')
O=ROOT/'runs/r53_setup'
D=ROOT.parent/'data_extra/R53_SPAN8'
OLD=D.parent/'SPAN8_PREP'
T=ROOT/'results/indoor_matched20261112/training'
URL='https://hf-mirror.com/datasets/JunweiZheng/s2d3d/resolve/85d4a2203aa3b2bf4c61817e32f39cea1ab24fbb/'
lut=np.full(256,255,dtype=np.uint8)
lut[[4,5,8,9,10,11,12,13]]=np.arange(8)
S=json.loads((T/'SPAN8_CLASS_STATS.json').read_bytes())
fit=json.loads((ROOT/'results/round13/transfer/fit_rgb.json').read_bytes())
pairs=[(k,json.loads(line)) for k in ['calib','heldout','fit','val'] for line in (T/f'split_{k}.jsonl').read_text().splitlines() if line.strip()]
assert len(pairs)==len({r['id'] for _,r in pairs})==1413
hashes={v['image_id']:v['input_sha256'] for p in ('calib','heldout') for v in json.loads((T.parent/f'inference_{p}.json').read_bytes())}
hashes.update(fit)
assert len(hashes)==1309
def digest(b):return hashlib.sha256(b).hexdigest()
def read(b):
 with Image.open(io.BytesIO(b)) as im:
  assert im.format=='PNG' and im.size==(1024,512)
  return np.array(im)
def one(task):
 k,r,f=task
 name=r['id']+'.png'
 assert name==Path(r[f]).name and r['area'] in ['area5','area2_4','area1_3_6'] and '/' not in name
 orig=OLD/r['area']/r[f]
 target=D/('images' if f=='image' else 'labels_trainid')/name
 if not target.exists():
  if '--check' in sys.argv:raise FileNotFoundError(target)
  if orig.is_file():target.symlink_to(orig)
  else:
   assert k in ['fit','val']
   url=URL+r['area']+('/rgb/' if f=='image' else '/semantic/')+name
   for retry in range(4):
    z=subprocess.run(['curl','-fsSL','--connect-timeout','8','--max-time','28',url],capture_output=True)
    if z.returncode==0:break
    if b'429' in z.stderr:raise RuntimeError('source rate limited')
    time.sleep(1.5*(retry+1))
   if z.returncode:raise ValueError(z.stderr.decode()[-140:])
   b=z.stdout
   a=read(b)
   if f=='image':
    assert a.shape==(512,1024,3)
    if r['id'] in hashes:assert digest(b)==hashes[r['id']]
   else:
    assert a.ndim==2 and np.isin(a,[*range(14),255]).all()
    buf=io.BytesIO();Image.fromarray(lut[a]).save(buf,format='PNG');b=buf.getvalue()
   tmp=target.with_suffix('.partial.'+str(os.getpid()))
   with tmp.open('xb') as out:out.write(b)
   os.link(tmp,target);tmp.unlink()
 b=target.read_bytes();v=read(b);sha=digest(b)
 if f=='image':
  assert v.shape==(512,1024,3)
  if r['id'] in hashes: assert sha==hashes[r['id']]
  return (k,r['id'],f,sha,None)
 assert v.shape==(512,1024) and np.isin(v,[*range(8),255]).all()
 return (k,r['id'],f,sha,np.bincount(v.ravel(),minlength=256)[:8])
def main():
 for part in ['images','labels_trainid','lists']: (D/part).mkdir(exist_ok=True,parents=True)
 stats={k:np.zeros(8,dtype='i8') for k in ['fit','calib','val','heldout']}
 records={};err=[];t=time.monotonic()
 jobs=[(k,r,f) for k,r in pairs for f in ['image','label']]
 for step in (0,1):
  todo=[j for j in jobs if (j[0] in ('calib','heldout'))==(step==0)]
  with cf.ThreadPoolExecutor(max_workers=12) as ex:
   q={ex.submit(one,j):j for j in todo}
   for i,job in enumerate(cf.as_completed(q)):
    try:
     k,id,f,sha,c=job.result()
     if c is not None:stats[k]+=c
     records.setdefault(id,dict(split=k))[f]=sha
    except Exception as e:
     j=q[job];err.append([j[0],j[1]['id'],j[2],repr(e)])
     if len(err)<5:print(err[-1],flush=True)
     if 'rate limited' in str(e) or len(err)>25:
      for u in q:u.cancel()
      raise
    if (i+1)%100==0 or i+1==len(todo):print(step,i+1,len(todo),'errors',len(err),'elapsed',round(time.monotonic()-t,1),flush=True)
  if err:raise RuntimeError(('missing',len(err),err[:3]))
 for k,c in stats.items():
  pct=100*c/S[k]['pixel_count']
  ref=np.array([S[k]['class_pixel_pct'][n] for n in S['classes']])
  print(k,'counts',c.tolist(),'max_pct_diff',abs(pct-ref).max(),flush=True)
  assert abs(pct-ref).max()<0.000051 and abs(c.sum()/S[k]['pixel_count']-S[k]['valid_ratio'])<=0.00000051
  names=[r['id']+'.png' for s,r in pairs if s==k]
  assert len(names)==S[k]['n_images']
  f=D/'lists'/f'{k}.txt';content=''.join(n+'\n' for n in names)
  if not f.exists():f.write_text(content)
  assert f.read_text()==content
 assert len(records)==1413
 dup=collections.Counter(rec['image'] for rec in records.values())
 print('duplicate RGB',len(dup),len(records),flush=True)
 assert len(dup)==1413
 summary=dict(url=URL,counts={k:c.tolist() for k,c in stats.items()},files=records)
 if (O/'data.json').exists():assert json.loads((O/'data.json').read_bytes())==summary
 else:
  with (O/'data.json').open('x') as h:json.dump(summary,h)
 print('PASS 1413 pairs',flush=True)
if __name__=='__main__':main()