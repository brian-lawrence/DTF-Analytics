"""Full-court Plotly visualizations; attack is always left."""
import numpy as np
import plotly.graph_objects as go
from src.models.threat import LENGTH, WIDTH, NX, NY, cell_centers

def court_lines(fig):
    color="#9ba8b6"
    for x0,x1,y0,y1 in [(-LENGTH/2,LENGTH/2,-WIDTH/2,WIDTH/2)]:
        fig.add_shape(type="rect", x0=x0,x1=x1,y0=y0,y1=y1,line=dict(color=color,width=1))
    fig.add_shape(type="line",x0=0,x1=0,y0=-WIDTH/2,y1=WIDTH/2,line=dict(color=color,width=1))
    fig.add_shape(type="circle",x0=-5.9,x1=5.9,y0=-5.9,y1=5.9,line=dict(color=color,width=1))
    for sign in [-1,1]:
        end=sign*LENGTH/2; ft=sign*(LENGTH/2-19.03); rim=sign*40.75
        fig.add_shape(type="rect",x0=min(end,ft),x1=max(end,ft),y0=-8.04,y1=8.04,line=dict(color=color,width=1))
        fig.add_shape(type="circle",x0=rim-.75,x1=rim+.75,y0=-.75,y1=.75,line=dict(color=color,width=2))
    fig.update_xaxes(range=[-LENGTH/2-1,LENGTH/2+1],title="Normalized x (ft) · attacking left",showgrid=False,zeroline=False)
    fig.update_yaxes(range=[-WIDTH/2-1,WIDTH/2+1],title="y (ft)",scaleanchor="x",scaleratio=1,showgrid=False,zeroline=False)
    fig.update_layout(height=360,margin=dict(l=15,r=15,t=45,b=15),legend=dict(orientation="h"))
    return fig

def heatmap(values, title, *, diverging=False, limits=None, start=None, end=None, unit="value"):
    v=np.asarray(values,dtype=float)
    c=cell_centers()
    kw={}
    if diverging:
        lim=max(float(np.max(np.abs(v))),1e-12)
        kw.update(zmin=-lim,zmax=lim)
    elif limits is not None: kw.update(zmin=limits[0],zmax=limits[1])
    fig=go.Figure(go.Heatmap(x=c[::NY,0], y=c[:NY,1], z=v.reshape(NX,NY).T,
        colorscale="RdBu" if diverging else "Viridis",colorbar=dict(title=unit),
        hovertemplate="x: %{x:.1f} ft<br>y: %{y:.1f} ft<br>value: %{z:.5f}<extra></extra>",**kw))
    if start is not None:
        fig.add_scatter(x=[start[0]],y=[start[1]],mode="markers",name="Start",marker=dict(color="white",size=11,line=dict(color="#111827",width=2)))
    if end is not None:
        fig.add_scatter(x=[end[0]],y=[end[1]],mode="markers",name="Observed destination",marker=dict(color="#f59e0b",symbol="x",size=13,line=dict(width=2)))
    fig.update_layout(title=title)
    return court_lines(fig)

def snapshot(players, handler=None, defender=None, end=None, ball=None):
    fig=go.Figure()
    for role,color in [("offense","#f59e0b"),("defense","#38bdf8"),("unknown","#999999")]:
        g=players[players.role==role]
        if g.empty: continue
        fig.add_scatter(x=g.x_norm,y=g.y_norm,mode="markers+text",text=g.player_id.astype(str),
          textposition="top center",name=role,marker=dict(size=15,color=color,line=dict(width=1,color="#182332")))
    for pid,name,color in [(handler,"Ball handler","#f59e0b"),(defender,"Nearest defender","#38bdf8")]:
        if pid is None: continue
        g=players[players.player_id.astype(str)==str(pid)]
        if len(g):
            fig.add_scatter(x=g.x_norm,y=g.y_norm,mode="markers",name=name,marker=dict(size=25,symbol="circle-open",color=color,line=dict(width=3)))
    if ball is not None:
        fig.add_scatter(x=[ball[0]],y=[ball[1]],mode="markers",name="Ball",marker=dict(color="#ffffff",size=7,line=dict(color="#a16207",width=1)))
    if end is not None: fig.add_scatter(x=[end[0]],y=[end[1]],mode="markers",name="Observed destination",marker=dict(color="#ef4444",symbol="x",size=14))
    return court_lines(fig)
