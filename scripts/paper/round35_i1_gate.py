"""NumPy-only query gate. Inputs contain no ground truth or held-out predictions."""
import numpy as np


def _score(x,heads):
    # Last two axes are (presence, recall) and (intercept, raw features).
    values=x @ heads[...,1:].reshape(-1,x.shape[-1]).T
    logits=values.reshape(len(x),-1,2)+heads[...,0].reshape(1,-1,2)
    scores=logits[...,0]-np.logaddexp(0.,-logits[...,1])
    return scores.mean(1).round(7)


def select(area,cheap,student,threshold,radius):
    """Choose indices without access to any additional descriptor."""
    if (area.shape!=(11,) or cheap.shape!=(11,32) or student.shape!=(2,33) or
            not np.isfinite(cheap).all() or not np.isfinite(area).all() or
            (area<0).any() or not np.isfinite(student).all() or
            not np.isfinite([threshold,radius]).all() or radius<0):
        raise ValueError("Invalid per-image gate input")
    valid=np.flatnonzero(area>=16)
    accepted=np.zeros(11,bool)
    if len(valid)==0:
        return accepted,valid
    s=_score(cheap[valid],student)
    accepted[valid]=s>threshold
    return accepted,valid[np.abs(s-threshold)<=radius]


def predict_one(area,cheap,student,teacher,threshold,radius,fetch):
    """Evaluate one panorama. fetch(indices) returns the nine optional feature columns."""
    accepted,ask=select(area,cheap,student,threshold,radius)
    if ask.size:
        extra=np.asarray(fetch(ask.copy()),dtype=np.float64)
        if extra.shape!=(len(ask),9) or not np.isfinite(extra).all():
            raise ValueError("Incomplete or invalid teacher features")
        if teacher.shape not in ((15,2,42),(2,42)) or not np.isfinite(teacher).all():
            raise ValueError("Unexpected teacher shape")
        x=np.column_stack((cheap[ask],extra))
        accepted[ask]=_score(x,teacher)>threshold
    return accepted,ask
