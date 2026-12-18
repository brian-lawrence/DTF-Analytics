"""Shared application controls and evidence displays."""
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from src.data import read_table, load_surface, read_tracking, PRESSURE
from src.metrics.core import by_group

@st.cache_data(show_spinner=False)
def table(name): return read_table(name)
@st.cache_data(show_spinner=False)
def surface(fold,h=4): return load_surface(fold,h)
@st.cache_data(show_spinner=False,max_entries=2)
def tracking(game): return read_tracking(game)

def frame_table(df, cols):
    st.dataframe(df[[c for c in cols if c in df]],hide_index=True,use_container_width=True)

def filters(df, prefix, pressure="pressure_category", court=True):
    a,b,c=st.columns(3)
    games=sorted(df.game_id.dropna().astype(str).unique())
    game=a.selectbox("Game",["All games"]+games,key=prefix+"game")
    if game!="All games": df=df[df.game_id.astype(str)==game]
    if pressure in df:
        choice=b.selectbox("Pressure",["All"]+[p for p in PRESSURE if p in set(df[pressure].dropna())],key=prefix+"pressure")
        if choice!="All": df=df[df[pressure]==choice]
    if court and "frontcourt" in df:
        area=c.selectbox("Court area",["All","Frontcourt","Backcourt"],key=prefix+"court")
        if area!="All": df=df[df.frontcourt.eq(area=="Frontcourt")]
    if df.empty:
        st.info("No observations for these filters.")
    return df

def metric_cards(items):
    for col,(label,value,help_) in zip(st.columns(len(items)),items):
        col.metric(label,value,help=help_)

def pressure_chart(df, metric, label, pressure="pressure_category", scale=1):
    if df.empty: return
    summary=by_group(df,metric,pressure)
    if summary.empty: return
    summary=summary.set_index(pressure).reindex(PRESSURE).dropna(subset=["mean"]).reset_index()
    for c in ["mean","ci_lower","ci_upper"]: summary[c]*=scale
    fig=go.Figure(go.Bar(x=summary[pressure], y=summary["mean"], 
      marker_color=["#36b5a3" if v>=0 else "#e8895b" for v in summary["mean"]],
      error_y=dict(type="data",array=(summary.ci_upper-summary["mean"]).clip(lower=0),
                   arrayminus=(summary["mean"]-summary.ci_lower).clip(lower=0),symmetric=False),
      customdata=summary[["observations","games"]],hovertemplate="%{x}<br>Mean: %{y:.5f}<br>Observations: %{customdata[0]}<br>Games: %{customdata[1]}<extra></extra>"))
    fig.add_hline(y=0,line_color="#8795a5")
    fig.update_layout(yaxis_title=label,height=350,margin=dict(t=12,b=15))
    st.plotly_chart(fig,use_container_width=True)
    st.caption("95% whole-game bootstrap intervals, conditional on the fitted models. No interval for a single game's data.")
    frame_table(summary,[pressure,"observations","games","mean","ci_lower","ci_upper"])

def row_picker(df,key):
    if df.empty: return None
    d=df.reset_index(drop=True)
    i=st.selectbox("Observation",list(range(len(d))),format_func=lambda i:f"Game {d.iloc[i].game_id} · frame {d.iloc[i].frame_idx}",key=key)
    return d.iloc[i]
