"""Read-only verification of local research exports."""
from pathlib import Path
import sys, hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.data import FINAL,DASHBOARD,COUNTS,PROB_COLS,read_table,load_surface

def main():
    failures=[]
    def check(label,ok):
        print(("PASS " if ok else "FAIL ")+label)
        if not ok: failures.append(label)
    check("Research completion marker", (FINAL/"RESEARCH_COMPLETE.json").is_file())
    tabs={}
    for name,count in COUNTS.items():
        try:
            df=read_table(name)
            tabs[name]=df
            check(f"{name}: {df.shape}",len(df)>0 and (count is None or len(df)==count))
        except Exception as e:
            check(f"{name}: {e}",False)
    if "destination_predictions" in tabs:
        d=tabs["destination_predictions"]
        pr=d[PROB_COLS].to_numpy(float)
        check("Destination probabilities normalized",np.isfinite(pr).all() and (pr>=0).all() and np.allclose(pr.sum(axis=1),1,atol=1e-5))
        check("Destination configuration counts",(d.groupby(["model","feature_set"]).size()==5918).all() and d.groupby(["model","feature_set"]).ngroups==8)
        check("Unique prediction keys",not d.duplicated(["game_id","frame_idx","model","feature_set"]).any())
        check("Fold isolation by game", (d.groupby("game_id").fold.nunique()==1).all() and d.game_id.nunique()==10 and d[["game_id","fold"]].drop_duplicates().groupby("fold").size().eq(2).all())
    if "personalized_funneling" in tabs:
        d=tabs["personalized_funneling"]
        check("PSA decomposition",np.allclose(d.consensus_pdtf-d.population_dtf,d.consensus_psa,atol=1e-6))
    if "shot_quality_suppression" in tabs:
        d=tabs["shot_quality_suppression"]
        check("SQS decomposition",np.allclose(d.esv_reference-d.esv_observed,d.sqs,atol=1e-6))
    if "possession_disruption" in tabs:
        d=tabs["possession_disruption"]
        check("ADS bounded",d.ads.between(0,1+1e-6).all())
    for f in range(1,6):
        for h in [2,4,6,8]:
            try: load_surface(f,h); check(f"xT fold {f} H{h}",True)
            except Exception as e: check(f"xT fold {f} H{h}: {e}",False)
    check("10 tracking player files",len(list((DASHBOARD/"tracking").glob("*_player_states.parquet")))==10)
    manifest=FINAL/"dashboard_checksums.csv"
    if manifest.is_file():
        for _,r in pd.read_csv(manifest).iterrows():
            p=DASHBOARD/str(r.relative_path).replace("\\","/")
            if not p.is_file() or p.stat().st_size!=int(r.bytes):
                check(f"Checksum {r.relative_path}",False);continue
            with p.open("rb") as stream:
                h=hashlib.file_digest(stream,"sha256").hexdigest()
            if h!=r.sha256: check(f"Checksum {r.relative_path}",False)
        if not any(x.startswith("Checksum") for x in failures): print("PASS Manifest byte counts and SHA-256")
    else: check("Checksum manifest",False)
    print(f"\n{'ARTIFACTS VERIFIED' if not failures else str(len(failures))+' CHECKS FAILED'}")
    return bool(failures)

if __name__=="__main__": sys.exit(main())
