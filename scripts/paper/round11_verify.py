"""Replay the published R11 statistics. No GPU, raw imagery or checkpoint needed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

GROUPS={
    "i1":["i1","i1_actions","i1_curve","i1_transfer","i1_local","i1_local_scope","i1_pixel",
          "i1_value","i1_graph"],
    "i2":["link_score","link_class","cost"],
    "i3":["active_score","active_joint","active_bounds","orbit_score","canon_score","canon_margin","cyclic_score"],
    "gpu":["lite_score","fold_score","q8_score","merge_score","pack_verify","speed"]
}


def verify(key):
    cmd=[sys.executable,"-B",str(Path(__file__).with_name("round11_"+key+".py"))]
    if key not in ("link_class","pack_verify"):
        cmd.append("verify")
    env={**os.environ,"PYTHONIOENCODING":"utf-8","OMP_NUM_THREADS":"1",
         "MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
    r=subprocess.run(cmd,env=env,capture_output=True,encoding="utf-8",errors="replace")
    if r.returncode:
        print("FAIL",key,r.stderr[-1400:],flush=True)
        return False
    print("PASS",key,flush=True)
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--group",choices=list(GROUPS)+["all"],default="all")
    p.add_argument("--jobs",type=int,choices=range(1,5),default=2)
    args=p.parse_args()
    names=sum(GROUPS.values(),[]) if args.group=="all" else GROUPS[args.group]
    with ThreadPoolExecutor(args.jobs) as pool:
        passed=list(pool.map(verify,names))
    print(f"Verified {sum(passed)}/{len(names)}")
    sys.exit(0 if all(passed) else 1)
