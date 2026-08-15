import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.common import load,inject_theme,insight,style_fig,PALETTE,BRAND

st.set_page_config(page_title="Persona & Predictive",page_icon="🧑",layout="wide")
inject_theme()
df=load()
P="Persona_GroundTruth"

st.title("🧑 Persona & Predictive Analysis")
st.caption("Who your customers are, and a forward-looking read on conversion.")

personas=sorted(df[P].unique())

# radar comparing personas
feats={"Concept appeal":"Q25_ConceptAppeal","Competitive":"Q26_CompGamesAppeal","Coaching":"Q27_CoachingAppeal",
       "Tournament":"Q28_TournamentAppeal","Price rating":"Q31_PriceRating","Join intent":"Q35_JoinIntent",
       "Frequency":"FE_FrequencyScore"}
rad=df.groupby(P)[list(feats.values())].mean()
radn=(rad-rad.min())/(rad.max()-rad.min())
fig=go.Figure()
for i,p in enumerate(personas):
    fig.add_trace(go.Scatterpolar(r=radn.loc[p].values,theta=list(feats.keys()),fill="toself",
                                  name=p,opacity=.5,line=dict(color=PALETTE[i%len(PALETTE)])))
fig.update_layout(polar=dict(radialaxis=dict(visible=True,range=[0,1])),paper_bgcolor="white",
                  height=520,title="Persona fingerprints (normalised 0–1 per axis)")
st.plotly_chart(fig,use_container_width=True)

# conversion rate by persona
conv=df.groupby(P)["Target_LikelyToConvert"].mean().mul(100).round(0).sort_values()
fig=px.bar(conv.reset_index(),x="Target_LikelyToConvert",y=P,orientation="h",color=P,
           text=conv.values.astype(int).astype(str)+"%",title="Conversion likelihood by persona")
fig.update_traces(textposition="outside");fig.update_layout(showlegend=False,xaxis_title="% likely to convert",yaxis_title="")
st.plotly_chart(style_fig(fig,400),use_container_width=True)

best=conv.index[-1];worst=conv.index[0]
insight(f"<b>{best}</b> converts at the highest rate and should anchor your launch messaging; "
        f"<b>{worst}</b> converts least — don't overspend chasing them early.")

# profile cards
st.subheader("Persona profile cards")
cols=st.columns(3)
for i,p in enumerate(personas):
    s=df[df[P]==p]
    with cols[i%3]:
        with st.container(border=True):
            st.markdown(f"**{p}**")
            st.caption(f"{len(s)} respondents ({len(s)/len(df)*100:.0f}%)")
            top_sport=s["Q6_CurrentSport"].mode().iloc[0]
            top_inc=s["Q30_TopIncentive"].mode().iloc[0]
            st.markdown(f"""
- Convert rate: **{s.Target_LikelyToConvert.mean()*100:.0f}%**
- Avg join intent: **{s.Q35_JoinIntent.mean():.1f}/5**
- Comes from: **{top_sport}**
- Top incentive: **{top_inc}**
- Avg spend now: **{s.Q10_SpendPerSession_AED.mean():.0f} AED/session**
""")

# predictive: expected converts if we reach each persona
st.subheader("Predictive: expected converts by segment focus")
sizes=df[P].value_counts()
exp=(sizes*df.groupby(P)["Target_LikelyToConvert"].mean()).round(0).sort_values(ascending=False)
fig=px.bar(exp.reset_index(),x=P,y="count" if "count" in exp.reset_index().columns else 0,
           color=P,title="Expected converts within current sample, by persona")
# rebuild cleanly
edf=exp.reset_index();edf.columns=["Persona","ExpectedConverts"]
fig=px.bar(edf,x="Persona",y="ExpectedConverts",text="ExpectedConverts",color="Persona",
           title="Expected converts within current sample, by persona")
fig.update_traces(textposition="outside");fig.update_layout(showlegend=False,xaxis_title="",yaxis_title="Expected converts")
st.plotly_chart(style_fig(fig,420),use_container_width=True)
insight(f"Concentrating early acquisition on <b>{edf.iloc[0]['Persona']}</b> yields the most converts per unit of "
        f"marketing reach — the highest-ROI segment to target first.")
