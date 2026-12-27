"""Fixed-score comparison using the R10 integrated ranking diagnostic."""
import argparse
from round11_i1 import (OUT, NAMES, read, digest, check, folds, DRAWS, SEED, np, RISK,
                        Path, write, same, predict, descriptors, load, ci, CAPS)
from round10_curve import curve


def replay(p,x,area,h,fold):
    with np.load(OUT/(p+".npz"),allow_pickle=False) as z:
        calibration=z["calibration"]
        keep=z["keep"]
    result={}
    for j,name in enumerate(RISK):
        s=np.zeros_like(area,dtype=float)
        for k in range(5):
            test=fold==k
            train=~(test|(fold==(k+1)%5))
            if name=="area":
                s[test]=area[test]
            elif name=="soft_iou":
                s[test]=x["confidence"][test,:,-1]
            else:
                s[test]=predict(x[name],train,h[train])[1][test]
            s[test]=s[test].round(7)
            for i in range(len(CAPS)):
                same(keep[test,i,j],(area[test]<16)|(s[test]>calibration[k,i,j,0]))
        result[name]=s
    return result


def run(verify):
    toy=curve(np.array([[20,20]]),np.array([[[20,0],[0,20],[0,0]]]),
              np.ones((1,2)),np.ones((1,1)))
    same(toy,[[20,30,15]])
    ids,x,a,c,h=load()
    fold=folds(ids)
    w=np.vstack([np.ones(100),np.random.default_rng(SEED).multinomial(100,np.full(100,.01),DRAWS)])
    report=dict(code=digest(Path(__file__)),design=digest(OUT/"curve_design.json"),
                reference=digest(Path(__file__).with_name("round10_curve.py")),
                metrics=digest(OUT/"metrics.json"),profiles={})
    for j,p in enumerate(NAMES):
        check(read(OUT/"metrics.json")["results"][p]["predictions"]==digest(OUT/(p+".npz")),
              "Underlying scores")
        scores=replay(p,descriptors(x[:,j],c[:,j]),a[:,j],h[:,j],fold)
        v={name:curve(a[:,j],h[:,j],s,w) for name,s in scores.items()}
        result=report["profiles"][p]={}
        for col,label in enumerate(("fpr20","fpr30","avg_0_to_30")):
            result[label]=dict(positive_recall={k:float(z[0,col]) for k,z in v.items()},
                delta_pp={"joint-"+k:ci(v["joint"][:,col]-z[:,col]) for k,z in v.items()
                          if k!="joint"})
        print(p,result["avg_0_to_30"],flush=True)
    if verify:
        same(report,read(OUT/"curve.json"))
        print("PASS R11 I1 fixed FPR rankings and gate replay")
    else:
        write(OUT/"curve.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["score","verify"])
    run(parser.parse_args().stage=="verify")
