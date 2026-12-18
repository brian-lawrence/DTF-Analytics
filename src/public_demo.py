"""Coach-first public dashboard: fictional tactics, followed by real aggregate evidence."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from src.coach_animation import render_animation_html
from src.coach_view import (LOCATIONS, TACTICS, PRESSURE, PREFERENCES,
                            make_coach_scenario, probability_columns)
from src.models.threat import LENGTH, WIDTH, NX, NY, coordinates_to_cells
from src.visualization.court import heatmap

COLORSCALE = [[0, '#14364c'], [.25, '#24768a'], [.60, '#41c4b3'], [1, '#f3db87']]


def _court_3d(p, peak, start):
    v, tri, chance = probability_columns(p)
    fig = go.Figure()
    # A solid, neutral court floor with regulation-scale footprint.
    fig.add_trace(go.Mesh3d(x=[-LENGTH/2,LENGTH/2,LENGTH/2,-LENGTH/2],
                            y=[-WIDTH/2,-WIDTH/2,WIDTH/2,WIDTH/2], z=[-.15]*4,
                            i=[0,0],j=[1,2],k=[2,3],color='#263649',
                            opacity=1,hoverinfo='skip',showlegend=False,lighting=dict(ambient=1)))
    # Mesh-based 3D histogram: one column per grid cell, shared scale across views.
    fig.add_trace(go.Mesh3d(x=v[:,0], y=v[:,1], z=v[:,2], i=tri[:,0], j=tri[:,1], k=tri[:,2],
                            intensity=chance, intensitymode='vertex', colorscale=COLORSCALE,
                            cmin=0, cmax=peak, showscale=True,
                            colorbar=dict(title='Chance (%)',len=.66,thickness=12,x=1.01),
                            flatshading=True, lighting=dict(ambient=.8,diffuse=.55,specular=.15,roughness=.8),
                            hovertemplate='Destination chance: %{intensity:.1f}%<extra></extra>',
                            showlegend=False, name='Destination chance'))
    # White linework at floor level; all segments in one trace.
    lines=[]
    def path(points): lines.extend(points + [(None,None,None)])
    z=.03; xh=LENGTH/2; yh=WIDTH/2
    path([(-xh,-yh,z),(xh,-yh,z),(xh,yh,z),(-xh,yh,z),(-xh,-yh,z)])
    path([(0,-yh,z),(0,yh,z)])
    theta=np.linspace(0,2*np.pi,65)
    path([(5.9*np.cos(t),5.9*np.sin(t),z) for t in theta])
    for sign in [-1,1]:
        end=sign*xh; ft=sign*(xh-19.03)
        path([(end,-8.04,z),(ft,-8.04,z),(ft,8.04,z),(end,8.04,z)])
        rim=sign*40.75
        path([(rim+1.3*np.cos(t),1.3*np.sin(t),z) for t in theta])
    fig.add_trace(go.Scatter3d(x=[p[0] for p in lines],y=[p[1] for p in lines],z=[p[2] for p in lines],
                    mode='lines',line=dict(color='#d7e6ec',width=3),hoverinfo='skip',showlegend=False))
    # Lift the location markers just above their columns so neither is obscured.
    # A dotted line drops back to the actual spatial location on the floor.
    for position, name, color, symbol in [(start,'Start','#ffb052','circle'),
                                         ((-40.75,0.),'Basket','#f7f5e8','diamond')]:
        h=float(p[int(coordinates_to_cells(*position))]*100)+max(.4,peak*.035)
        fig.add_trace(go.Scatter3d(x=[position[0],position[0]],y=[position[1],position[1]],z=[.05,h],
            mode='lines',line=dict(color=color,width=3,dash='dot'),hoverinfo='skip',showlegend=False))
        fig.add_trace(go.Scatter3d(x=[position[0]],y=[position[1]],z=[h],mode='markers+text',
            text=[name],textposition='top center',textfont=dict(color=color,size=11),
            marker=dict(size=6,color=color,symbol=symbol),hovertemplate=name+'<extra></extra>',showlegend=False))
    fig.update_layout(height=390, margin=dict(l=0,r=0,t=0,b=0),
        paper_bgcolor='rgba(0,0,0,0)', showlegend=False,
        scene=dict(bgcolor='rgba(0,0,0,0)',aspectmode='manual',
            aspectratio=dict(x=1.85,y=1,z=.63),
            xaxis=dict(range=[-xh-2,xh+2],title='',showgrid=False,showticklabels=False,showbackground=False,zeroline=False),
            yaxis=dict(range=[-yh-2,yh+2],title='',showgrid=False,showticklabels=False,showbackground=False,zeroline=False),
            zaxis=dict(range=[-.2,peak*1.17],title='Chance %',showgrid=True,gridcolor='#4a5c70',showbackground=False,zeroline=False,nticks=4),
            camera=dict(eye=dict(x=1.1,y=-1.75,z=1.25),projection=dict(type='orthographic'))))
    return fig


def _court_2d(p, peak, start):
    fig=heatmap(p*100,'',limits=(0,peak),start=start,unit='Chance %')
    fig.update_traces(colorscale=COLORSCALE,selector=dict(type='heatmap'),
        hovertemplate='Destination chance: %{z:.1f}%<extra></extra>')
    fig.update_xaxes(showticklabels=False,title='Attacking basket on the left')
    fig.update_yaxes(showticklabels=False,title='')
    fig.update_layout(height=310,margin=dict(l=5,r=5,t=10,b=20),showlegend=False)
    return fig


def _tactic():
    st.header('Where would you guide the ball handler?')
    st.caption('Choose a starting position and a defensive plan. Play both scenarios to see where the ball handler might be guided in this fictional example.')
    st.info('Interactive illustration only — no real player trajectories or trained-model predictions are used here.')
    a,b,c=st.columns([1,1.25,.9])
    location=a.selectbox('Starting position',list(LOCATIONS))
    tactic=b.selectbox('Defensive plan',list(TACTICS),index=1)
    pressure=c.selectbox('Pressure',list(PRESSURE),index=1,disabled=tactic=='No added pressure')
    s=make_coach_scenario(location,tactic,pressure,'No wing preference')
    o=s['funneling']; relative=s['relative_change']; delta=100*(s['near_after']-s['near_before'])
    if abs(relative)<1e-7:
        st.info('Same threat: without a change in the destination distribution, the threat score stays the same.')
    elif relative<0:
        st.success(f'In this fictional example, the tactic lowers expected spatial threat by {abs(relative):.1f}%.')
    else:
        st.warning(f'In this fictional example, the tactic raises expected spatial threat by {relative:.1f}%.')
    st.write(f"**Near the basket:** about {100*s['near_before']:.0f} out of 100 possible destinations before, versus {100*s['near_after']:.0f} with the selected tactic ({delta:+.1f} percentage points).")
    st.subheader('See the movement')
    components.html(render_animation_html(s,tactic,pressure),height=600,scrolling=True)
    st.caption('Press Play, then Player close-up to follow the two figures. Brighter floor zones are more likely endpoints. “Near rim” means a cell center within 15 ft of the attacking basket. A lower threat score means a less dangerous destination in this toy scenario.')
    with st.expander('Explore the destination probabilities in detail'):
        view=st.radio('Court view',['3D court','Top-down court'],horizontal=True)
        if view=='3D court':
            st.caption('Drag to rotate; scroll to zoom. Taller and brighter columns mean a more likely next location. Column height is probability, not player height.')
        else:
            st.caption('Brighter cells mean a more likely next location. Both courts use the same color scale.')
        a,b=st.columns(2)
        peak=float(max(s['off'].max(),s['def'].max())*100)
        chart=_court_3d if view=='3D court' else _court_2d
        for col,probs,heading,key in [(a,s['off'],'Before the tactic','before'),(b,s['def'],'With the tactic','after')]:
            with col:
                st.subheader(heading)
                st.plotly_chart(chart(probs,peak,s['start']),use_container_width=True,key='court_'+key,config={'displaylogo':False,'scrollZoom':True})
        if view=='3D court': st.caption('Orange dot = starting position; white diamond = attacking basket. Marker stems point to their floor locations. Same vertical and color scales in both courts.')
        else: st.caption('White dot = starting position. Both courts attack left.')
    st.subheader('What if this attacker prefers one wing?')
    st.write('A destination that is safe against one attacker may be dangerous against another. Choose a fictional shooting preference to revalue the same movement.')
    preference=st.selectbox('Attacker shooting profile',list(PREFERENCES))
    personal=make_coach_scenario(location,tactic,pressure,preference)['personalization']
    a,b=st.columns(2)
    a.metric('Generic threat reduction',f"{personal['dtf']:+.3f}")
    b.metric('Player-adjusted threat reduction',f"{personal['pdtf']:+.3f}")
    if abs(personal['psa'])<1e-8:
        st.caption('The fictional shooting preference does not change the result for this setup.')
    elif personal['psa']>0:
        st.caption('The same tactic looks more favorable when the attacker’s hypothetical shooting preference is included.')
    else:
        st.caption('The same tactic looks less favorable when the attacker’s hypothetical shooting preference is included.')
    with st.expander('How the numbers work'):
        st.write('Each of the 50 cells is assigned an illustrative scoring value. Multiply each value by the chance of ending in that cell, then add the products. DTF is threat before minus threat with the tactic. Positive DTF means lower modeled threat. Player-adjusted DTF uses a fictional player value map; PSA is the difference between adjusted and generic DTF.')
        st.code(f"DTF = {o['oet']:.5f} - {o['det']:.5f} = {o['dtf']:+.5f}\nPSA = {personal['pdtf']:.5f} - {personal['dtf']:.5f} = {personal['psa']:+.5f}")
        st.caption('All scenario choices map to transparent toy formulas. They do not estimate the consequences of a real coaching intervention.')


def _performance_chart(task):
    rows={
        'Predict where the player moves': (['Constant velocity','Offense-only XGBoost','Defense-aware XGBoost'],[10.9464,7.1263,7.0188],'Mean prediction error (ft)'),
        'Predict the destination zone': (['Spatial frequency','Offense-only random forest','Defense-aware random forest'],[2.4654,2.03359,2.01834],'Log loss (lower is better)'),
        'Predict the next action': (['Contextual prior','Offense-only XGBoost','Defense-aware XGBoost'],[.9256,.86465,.82734],'Log loss (lower is better)'),
    }
    labels,values,axis=rows[task]
    fig=go.Figure(go.Bar(y=labels,x=values,orientation='h',marker_color=['#74869b','#9cb8c7','#29bfab'],text=[f'{v:.3f}' for v in values],textposition='outside',cliponaxis=False,hovertemplate='%{y}: %{x:.4f}<extra></extra>'))
    fig.update_layout(height=250,margin=dict(t=10,b=10,l=10,r=35),xaxis_title=axis,yaxis=dict(autorange='reversed'),xaxis=dict(range=[0,max(values)*1.18]),showlegend=False)
    return fig,values


def _evidence(research_available):
    st.header('What did the real games tell us?')
    st.caption('Reported aggregate results from the completed notebook; no match data or fitted model is loaded in this public view.')
    a,b,c,d=st.columns(4)
    a.metric('Games','10'); b.metric('Movement windows','5,918'); c.metric('Action windows','9,814'); d.metric('Reliable shots','1,257')
    st.subheader('Defensive information improves prediction')
    task=st.selectbox('Choose a prediction task',['Predict where the player moves','Predict the destination zone','Predict the next action'])
    fig,v=_performance_chart(task)
    a,b=st.columns(2)
    a.metric('Better than simple baseline',f'{100*(v[0]-v[2])/v[0]:.1f}%')
    b.metric('Extra gain from defensive features',f'{100*(v[1]-v[2])/v[1]:.1f}%')
    st.plotly_chart(fig,use_container_width=True,key='research_performance')
    st.caption('Lower error is better. Log loss penalizes incorrect predicted probabilities, especially confident wrong guesses. The tasks use different held-out cohorts.')
    st.subheader('Did defenders systematically lower threat?')
    st.info('Not established across these games. The average change was close to zero, and the confidence interval includes zero.')
    fig=go.Figure(go.Scatter(x=[-.000573],y=['Overall estimate'],mode='markers',marker=dict(size=13,color='#29bfab'),error_x=dict(type='data',symmetric=False,array=[.000147+.000573],arrayminus=[.001309-.000573],thickness=2,width=7)))
    fig.add_vline(x=0,line_dash='dash',line_color='#b7c6d6')
    fig.update_layout(height=150,margin=dict(t=5,b=5,l=5,r=5),xaxis_title='DTF (discounted expected points)',xaxis=dict(range=[-.0016,.00045]))
    st.plotly_chart(fig,use_container_width=True,key='research_dtf')
    st.caption('Mean −0.000573; 95% game-cluster interval −0.001309 to +0.000147. Positive DTF indicates lower predicted destination threat. Individual estimates also depend on the model.')
    st.subheader('Shot contesting: tight coverage and shot quality')
    st.write('For shots that were actually attempted, tight coverage was associated with a lower expected shot value relative to the model’s contextual distance reference.')
    sq=pd.DataFrame({'Pressure':['Tight','Moderate','Loose','Unpressured'],'Mean SQS':[.04864,.001,-.13057,-.42720],'Shots':[428,565,209,55]})
    fig=go.Figure(go.Bar(x=sq.Pressure,y=sq['Mean SQS'],marker_color=['#29bfab','#74869b','#b99067','#b99067'],customdata=sq.Shots,text=[f'{x:+.3f}' for x in sq['Mean SQS']],textposition='outside',cliponaxis=False,hovertemplate='%{x}: %{y:+.4f} expected points per shot (%{customdata} shots)<extra></extra>'))
    fig.update_layout(height=300,margin=dict(t=5,b=5),yaxis=dict(title='Reference − observed expected points / shot',range=[-.49,.10]))
    st.plotly_chart(fig,use_container_width=True,key='research_sqs')
    st.caption('Positive means lower expected shot value; negative means higher. The comparison is conditional on a shot and depends on the chosen distance reference. It is not a causal effect.')
    st.subheader('What can coaches take away?')
    st.markdown('- Use movement distributions to review where ball handlers are guided, not simply whether they reached the rim.\n- Assess the opponent’s shooting strengths before choosing a steering tactic.\n- Keep movement, next-action prediction and shot pressure separate; no single metric establishes defensive ability.')
    with st.expander('More research detail and limitations'):
        st.write('The study uses 91,918 ball-handler observations, five game-held-out folds and a 50-cell expected-threat map. Primary movement predictions use two-second continuing-touch windows. Expected threat is discounted over time (primary half-life: four seconds).')
        st.write('Personalization: 1,250 directly detected interaction windows, mean absolute adjustment 0.000944 discounted expected points, with no material direction changes at the primary setting. Season profiles may overlap held-out games, making the analysis retrospective.')
        st.write('Individual defender profiles are exploratory: most have only one game, and nearest-defender attribution misses help defense and team schemes. The sample is small; the uncertainty intervals condition on fitted models. Prediction gains do not establish causal influence.')
    with st.expander('Reproduce the full dashboard'):
        st.write('The original eight-page research dashboard uses the authorized dataset and local research exports. Follow REPRODUCE.md in the repository. The portable workflow was syntax-checked, not independently rerun end to end.')
        st.code('python scripts/reproduce.py --data-dir /path/to/authorized-dataset')
        if research_available: st.caption('Local exports found. Select Research exports in the sidebar to open the complete dashboard.')


def render_demo(research_available=False):
    st.sidebar.header('Explore')
    page=st.sidebar.radio('View',['Try a defensive tactic','Research findings'],label_visibility='collapsed')
    st.sidebar.caption('Public demo · real research summaries and a fictional interactive scenario. No competition data is loaded.')
    st.title('Defensive Threat Funneling')
    st.markdown('**Can a defender guide an attacker toward less dangerous areas?**')
    if page=='Try a defensive tactic': _tactic()
    else: _evidence(research_available)
