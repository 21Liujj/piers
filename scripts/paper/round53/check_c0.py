"""Check C0 against R13's first calibration record without scoring on the test split."""
from preflight import DATA, R, CKPT, tr
from round13_transfer import Posterior
from round13_transfer_score import sample_index, encode, ARMS
from PIL import Image
import numpy as np
import hashlib
with np.load(R/'results/round13/transfer/samples.npz',allow_pickle=False) as z:
    k=str(z['ids'][0])
    ref=z['x'][0,ARMS.index('c4_index')]
    y=z['y'][0]
    digest=str(z['gt_sha'][0])
assert k+'.png' in (DATA/'lists/calib.txt').read_text().splitlines()
im=DATA/'images'/(k+'.png')
lab=DATA/'labels_trainid'/(k+'.png')
assert hashlib.sha256(lab.read_bytes()).hexdigest()==digest
ix=sample_index(k)
with Image.open(lab) as m:
    assert np.array_equal(np.asarray(m).ravel()[ix],y)
with Image.open(im) as m:
    rgb=np.array(m.convert('RGB'))
model=Posterior(CKPT)
prob,pred,delta=model.export(rgb,'c4_index')
tmp=np.rint(-encode(prob.reshape(8,-1)[:,ix].T)*2048).astype(np.uint16)
print('c4_index',k,delta,tmp.shape,'mismatches',int((tmp!=ref).sum()),'absmax',int(np.abs(tmp.astype(int)-ref).max()))
assert delta==0 and np.array_equal(tmp,ref)
print('PASS R13 first calibration sample')
