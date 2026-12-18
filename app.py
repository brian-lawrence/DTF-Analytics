"""Defensive Threat Funneling — a dashboard over the finalized research artifacts."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from src.data import DASHBOARD, FINAL, ROOT, COUNTS, MODELS, pair_probabilities, normalize_ids
from src.metrics.core import funneling, cluster_ci
from src.visualization.court import heatmap, snapshot
from src.ui import table, surface, tracking, frame_table, filters, metric_cards, pressure_chart, row_picker
from src.public_demo import render_demo

st.set_page_config(page_title="Defensive Threat Funneling",page_icon="🏀",layout="wide")
st.sidebar.title("DTF / Basketball")
st.sidebar.caption("Analytics Cup 2.0 · ACB tracking")
missing=[n for n in COUNTS if not (DASHBOARD/f"{n}.parquet").is_file()]
research_available = not missing
mode = st.sidebar.radio("Data mode", ["Research exports", "Public demo"] if research_available else ["Public demo"],
                         index=0, key="data_mode")
if mode == "Public demo":
    render_demo(research_available=research_available)
    st.stop()

st.sidebar.markdown("**10 games · game-held-out evaluation**")
page=st.sidebar.radio("Explore",["Research overview","Threat & destination","Personalized threat","Possession disruption","Shot quality","Defender profiles","Tactical cases","Model evaluation"],label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Descriptive model comparisons, not causal estimates of points prevented.")

def overview():
    st.title("Defensive Threat Funneling")
    st.markdown("**Where does the offense go when defensive context is included?**")
    st.write("Compare offensive-only and defense-aware predictions of the ball handler’s next location, then value the redistribution using a time-discounted expected-threat map.")
    metric_cards([("Movement windows","5,918","Held-out continuing same-touch windows."),("Direct interactions","1,250","Selected individual interactions with detected endpoints."),("Action windows","9,814","Held-out action-label cohort."),("Reliable shots","1,257","Reference-supported shot cohort.")])
    f=table("funneling_windows")
    lo,hi=cluster_ci(f,"consensus_dtf")
    left,right=st.columns([1,1])
    with left:
        st.subheader("Overall funneling")
        st.metric("Mean consensus DTF",f'{f.consensus_dtf.mean():+.6f}')
        st.caption(f"95% game-cluster interval: {lo:+.6f} to {hi:+.6f} discounted expected points.")
        st.write("The overall interval crosses zero. The evidence does not establish systematic positive funneling across these games.")
        st.write("Positive DTF indicates lower predicted threat with defensive features; it does not show that an individual caused the change.")
    with right:
        st.plotly_chart(heatmap(surface(1), "Example held-out fold · four-second xT half-life", unit="xT"),use_container_width=True)
    st.subheader("Main findings")
    for _,r in table("research_findings").iterrows():
        with st.expander(str(r.component)):
            st.write(r.finding)
            st.caption(f"Sample: {r.sample_size} · {r.get('evidence_type','Research evidence')}")
            st.write(r.interpretation)
    st.subheader("Limitations")
    frame_table(table("research_limitations"),["category","limitation"])

def destination_detail(row, key, default_model="random_forest"):
    model=st.selectbox("Destination classifier",list(MODELS),index=list(MODELS).index(default_model),key=key+"model")
    h=st.selectbox("xT half-life (seconds)",[2,4,6,8],index=1,key=key+"half")
    prob=table("destination_predictions")
    try:
        po,pd_,fold=pair_probabilities(prob,row.game_id,row.frame_idx,model)
        v=surface(fold,h)
    except (ValueError,FileNotFoundError) as e:
        st.warning(str(e)); return
    start=(row.x_norm,row.y_norm); end=(row.future_x_norm,row.future_y_norm)
    z=funneling(po,pd_,v,row.destination_cell)
    metric_cards([("Offensive expectation",f'{z["oet"]:.4f}',"Predicted destination xT"),("Defense-aware expectation",f'{z["det"]:.4f}',"Predicted destination xT"),("DTF",f'{z["dtf"]:+.5f}',"Offensive minus defense-aware expectation"),("Distribution shift",f'{100*z["total_variation"]:.1f}%',"Total variation between probability distributions")])
    a,b=st.columns(2)
    maxp=max(po.max(),pd_.max())
    for col,p,title in [(a,po,"Offensive-only probability"),(b,pd_,"Defense-aware probability")]:
        col.plotly_chart(heatmap(p,title,limits=(0,float(maxp)),start=start,end=end,unit="probability"),use_container_width=True)
    a,b=st.columns(2)
    a.plotly_chart(heatmap(pd_-po,"Probability shift · defense minus offense",diverging=True,start=start,end=end,unit="Δ probability"),use_container_width=True)
    b.plotly_chart(heatmap((po-pd_)*v,"Each cell's contribution to DTF",diverging=True,start=start,end=end,unit="Δ xT"),use_container_width=True)
    st.caption(f"Model-specific calculation using fold {fold}. Changing half-life changes the valuation, not the two-second movement horizon. The signed contribution map sums to DTF.")

def threat():
    st.title("Threat & destination")
    st.write("Positive DTF = a lower predicted destination value after including defensive information.")
    f=filters(table("funneling_windows"),"dtf")
    if f.empty:return
    metric_cards([("Windows",f"{len(f):,}","Continuing movement windows"),("Consensus DTF",f"{f.consensus_dtf.mean():+.5f}","Equal-weight mean across three destination classifiers"),("Model disagreement",f"{f.model_disagreement.mean():.5f}","Mean exported model disagreement")])
    pressure_chart(f,"consensus_dtf","Mean DTF (discounted expected points)")
    st.subheader("Inspect an individual prediction")
    row=row_picker(f,"dtfrow")
    if row is not None: destination_detail(row,"dtfdetail")
    st.subheader("Fold-specific threat surface")
    a,b=st.columns(2)
    fold=a.selectbox("Fold",[1,2,3,4,5],key="surfacefold")
    h=b.selectbox("Half-life",[2,4,6,8],index=1,key="surfacehl")
    st.plotly_chart(heatmap(surface(fold,h),f"Fold {fold} / H{h}",unit="xT"),use_container_width=True)

def personalized():
    st.title("Personalized threat")
    st.write("Revalue the same destination distribution using the attacker's regional shooting tendencies. Population movement dynamics remain fixed.")
    st.warning("Retrospective scouting: full-season aggregates can include held-out games. Do not interpret this as prospective performance.")
    data=table("personalized_funneling")
    f=filters(data,"personal",court=False)
    if f.empty:return
    id_col="canonical_attacker_id"
    choices=f[[id_col]+(["attacker_name"] if "attacker_name" in f else [])].drop_duplicates(id_col)
    names=choices.set_index(id_col)["attacker_name"].fillna("Player").astype(str).to_dict() if "attacker_name" in choices else {}
    ids=sorted(f[id_col].dropna().astype(str).unique())
    player=st.selectbox("Attacker",["All"]+ids,format_func=lambda p:f"{names.get(p) or 'Player'} · {p}" if p!="All" else p)
    if player!="All": f=f[f[id_col]==player]
    metric_cards([("Windows",f"{len(f):,}","Directly detected interactions"),("Population DTF",f"{f.population_dtf.mean():+.5f}","Population reward surface"),("Personalized DTF",f"{f.consensus_pdtf.mean():+.5f}","Personalized reward surface"),("Mean |PSA|",f"{f.consensus_psa.abs().mean():.5f}","Magnitude of personalization adjustment")])
    fig=px.scatter(f,x="population_dtf",y="consensus_pdtf",color="consensus_psa",color_continuous_scale="RdBu",color_continuous_midpoint=0,hover_data=["game_id","frame_idx",id_col],labels={"population_dtf":"Population DTF","consensus_pdtf":"Personalized DTF"})
    low=min(f.population_dtf.min(),f.consensus_pdtf.min()); high=max(f.population_dtf.max(),f.consensus_pdtf.max())
    fig.add_scatter(x=[low,high],y=[low,high],mode="lines",name="No adjustment",line=dict(color="gray",dash="dash"))
    st.plotly_chart(fig,use_container_width=True)
    frame_table(f,["game_id","frame_idx","attacker_name","canonical_attacker_id","population_dtf","consensus_pdtf","consensus_psa"])
    row=row_picker(f,"personrow")
    if row is None:return
    path=FINAL.parent/"player_specific_threat"/"personalized_xt_surfaces.parquet"
    if path.is_file():
        grids=normalize_ids(pd.read_parquet(path))
        g=grids[(grids.canonical_player_id==str(row.canonical_attacker_id)) & (grids.fold==row.fold) & (grids.prior_strength==25)].sort_values("cell_id")
        if len(g)==50 and g.cell_id.tolist()==list(range(50)):
            a,b=st.columns(2)
            upper=max(g.population_xt.max(),g.personal_xt.max())
            a.plotly_chart(heatmap(g.population_xt,"Population surface",limits=(0,upper),unit="xT"),use_container_width=True)
            b.plotly_chart(heatmap(g.personal_xt,"Attacker surface",limits=(0,upper),unit="xT"),use_container_width=True)
            st.plotly_chart(heatmap(g.xt_adjustment,"Personalized minus population",diverging=True,unit="Δ xT"),use_container_width=True)
        else: st.info("No matching personalized surface for this fold and attacker.")
    else: st.caption("Optional: add the personalized surface export from player_specific_threat to display attacker-specific maps.")

def possession():
    st.title("Possession disruption")
    st.write("Two-second action predictions: continue, pass, shot, turnover and stoppage. These are modeled probability changes, not causal event counts.")
    f=filters(table("possession_disruption"),"action")
    if f.empty:return
    metric_cards([("Windows",f"{len(f):,}","Non-overlapping action anchors"),("Turnover uplift",f"{100*f.tpu.mean():+.2f} pp","Defense-aware minus offensive turnover probability"),("Shot uplift",f"{100*f.spu.mean():+.2f} pp","Defense-aware minus offensive shot probability"),("Action shift",f"{100*f.ads.mean():.2f}%","Average model-specific total variation")])
    cols={"tpu":"Turnover uplift","cps":"Continuation suppression","spu":"Shot uplift","ppu":"Pass uplift","ads":"Action distribution shift"}
    m=st.selectbox("Metric",list(cols),format_func=cols.get)
    pressure_chart(f,m,cols[m]+(" (%)" if m=="ads" else " (percentage points)"),scale=100)
    st.caption("ADS measures redistribution magnitude, not effectiveness. Turnover is rare and prediction precision is limited.")
    frame_table(f,["game_id","frame_idx","disruption_target","pressure_category","tpu","cps","spu","ppu","ads"])

def shot():
    st.title("Shot quality suppression")
    st.write("Difference between expected shot value at the contextual reference defender distance and expected value at the observed distance.")
    f=filters(table("reliable_shot_quality"),"shot",pressure="sqs_pressure_category",court=False)
    if f.empty:return
    refs={"sqs_q25":"25th percentile","sqs":"Median","sqs_q75":"75th percentile"}
    m=st.radio("Contextual distance reference",list(refs),index=1,format_func=refs.get,horizontal=True)
    metric_cards([("Reliable shots",f"{len(f):,}","Reference-supported shots"),("Mean SQS",f"{f[m].mean():+.4f}","Expected points per shot"),("Positive SQS",f"{100*f[m].gt(0).mean():.1f}%","Lower value than model reference")])
    pressure_chart(f,m,"Mean SQS (expected points per shot)",pressure="sqs_pressure_category")
    st.caption("Conditional on attempts occurring. Reference sensitivity and monotonic distance response are model properties, not independent proof of defensive impact.")
    frame_table(f,["game_id","shooterId","closestDefId","shotType","closestDefDist","reference_distance","reference_support","esv_observed","esv_reference",m])

def defenders():
    st.title("Defender profiles")
    st.warning("Exploratory sample profiles, not player rankings. Nearest-defender attribution omits schemes and help defense; most players appear in one game.")
    f=table("defender_shrunk_profiles")
    a,b=st.columns(2)
    n=a.slider("Minimum touch clusters",1,30,5)
    games=b.radio("Minimum games",[1,2],horizontal=True)
    f=f[(f.touch_clusters>=n)&(f.games>=games)].sort_values("touch_clusters",ascending=False)
    st.metric("Profiles with this coverage",len(f))
    if f.empty:return
    frame_table(f,["defender_id","touch_clusters","games","coverage_status","raw_dtf","offensive_adjusted_dtf","pressure_adjusted_dtf","pressure_adjusted_dtf_shrunk_k15"])
    fig=px.scatter(f,x="raw_dtf",y="pressure_adjusted_dtf_shrunk_k15",size="touch_clusters",color="games",hover_name="defender_id",labels={"raw_dtf":"Raw DTF","pressure_adjusted_dtf_shrunk_k15":"Pressure-adjusted, shrunk DTF (k=15)"})
    fig.add_hline(y=0); fig.add_vline(x=0)
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Each point represents a sampled defender. Adjustment describes residual estimated DTF, not independently measured ability.")

def cases():
    st.title("Tactical case explorer")
    st.caption("Illustrative extremes selected by the research notebook; they are not representative samples.")
    c=table("tactical_cases")
    component=st.selectbox("Component",c.component.unique())
    c=c[c.component==component]
    ids=c.case_id.tolist()
    case_id=st.selectbox("Case",ids,format_func=lambda cid: f"{cid} · {c.loc[c.case_id==cid,'metric'].iloc[0]} · {c.loc[c.case_id==cid,'case_type'].iloc[0]}")
    r=c[c.case_id==case_id].iloc[0]
    st.metric(str(r.metric),f"{r.metric_value:+.5f}")
    frame_table(pd.DataFrame([r]),["case_id","game_id","frame_idx","attacker_id","defender_id","attacker_name","defender_name","pressure_category","selection_method"])
    f=table("funneling_windows")
    match=f[(f.game_id==r.game_id)&(f.frame_idx==r.frame_idx)]
    end=None
    if len(match)==1:
        w=match.iloc[0]; end=(w.future_x_norm,w.future_y_norm)
    try:
        tr=tracking(r.game_id)
        players=tr[tr.frame_idx==r.frame_idx]
        if not players.empty:
            handler=r.get("attacker_id"); defender=r.get("defender_id")
            if pd.isna(handler) and len(match): handler=match.iloc[0].player_id
            if pd.isna(defender) and len(match): defender=match.iloc[0].nearest_defender_id
            st.plotly_chart(snapshot(players,handler,defender,end),use_container_width=True)
            st.caption("Exact available normalized tracking frame. Player IDs label positions; orange = offense, blue = defense. Red X is the observed two-second destination if a matching movement window exists. Ball marker is not loaded.")
        else:
            st.info("No synchronized tracking at this exact anchor; a neighboring frame is not substituted.")
    except FileNotFoundError: st.info("Tracking exports not found.")
    if len(match)==1 and component in ["Defensive Threat Funneling","Personalized Funneling","Personalization Adjustment"]:
        st.subheader("Population destination prediction")
        destination_detail(match.iloc[0],"case")

def evaluation():
    st.title("Model evaluation")
    f=table("model_performance")
    component=st.selectbox("Task",f.component.unique())
    f=f[f.component==component]
    metric=st.selectbox("Metric",f.metric.unique())
    d=f[f.metric==metric].sort_values("value",ascending=bool(f[f.metric==metric].lower_is_better.iloc[0]))
    fig=px.bar(d,x="value",y="model",orientation="h",text_auto=".4f",labels={"value":metric,"model":""})
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig,use_container_width=True)
    frame_table(d,["model","metric","value","observations"])
    st.caption("Held-out by game; best observed configurations are descriptive comparisons, not externally validated selections.")
    st.subheader("Metric definitions")
    frame_table(table("metric_dictionary"),["metric","name","formula","unit","interpretation"])
    st.subheader("Research limitations")
    frame_table(table("research_limitations"),["category","limitation"])

try:
    {"Research overview":overview,"Threat & destination":threat,"Personalized threat":personalized,
     "Possession disruption":possession,"Shot quality":shot,"Defender profiles":defenders,
     "Tactical cases":cases,"Model evaluation":evaluation}[page]()
except (FileNotFoundError,ValueError,KeyError) as exc:
    st.error(f"Could not display this view: {exc}")
    st.caption("Run python scripts/verify_artifacts.py and retain the original notebook exports.")
