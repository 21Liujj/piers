"""Run from the research checkout root after the original-model inference."""
import numpy as np, json, hashlib
from pathlib import Path
from PIL import Image
base=Path('runs/round6/original/original')
old=Path('../piers-main/runs/DENSEPASS-PAIRED-COMPLETE-V3-20261109-r1')
idx=json.loads((old/'SCORER_ONLY_INDEX.json').read_text())
lut=np.full(256,255,np.uint8);lut[:19]=idx['map19_to13']
def hist(y,b):
 ok=y!=255
 return np.bincount(13*y[ok].astype(int)+b[ok],minlength=169).reshape(13,13)
rec=[]
for row in idx['images']:
 k=row['image_id']
 f=Path(row['GT_path'])
 assert hashlib.sha256(f.read_bytes()).hexdigest()==row['GT_sha256']
 gt=lut[np.asarray(Image.open(f))]
 a=np.asarray(Image.open(base/f'{k}.png'))
 b=np.asarray(Image.open(old/'original'/k/'prediction.png'))
 assert a.shape==b.shape==gt.shape and max(a.max(),b.max())<13
 audit=json.loads((base/f'{k}.json').read_text())
 assert audit['forward_calls']==18 and not audit['ground_truth_reads']
 rec.append((k,int((a!=b).sum()),hist(gt,a),hist(gt,b)))
assert len(rec)==len(set(r[0] for r in rec))==100
out={'images':len(rec),'different_pixels':sum(r[1] for r in rec),'changed':{r[0]:r[1] for r in rec if r[1]}}
for i,name in [(2,'a800'),(3,'archive')]:
 h=sum(r[i] for r in rec)
 out[name]=100*(h.diagonal()/(h.sum(0)+h.sum(1)-h.diagonal())).mean()
print(out['different_pixels'],len(out['changed']),out['a800'],out['archive'])
for i,name in [(2,'a800'),(3,'archive')]:
 out[name+'_hist']=sum(r[i] for r in rec).tolist()
with open('runs/round6/original/audit_score.json','x') as f: json.dump(out,f,indent=2)
