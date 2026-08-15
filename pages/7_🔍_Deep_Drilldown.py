import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from utils.common import load,inject_theme,insight,style_fig,multiselect_pct,PALETTE

st.set_page_config(page_title="Deep Drill-down",page_icon="🔍",layout="wide")
inject_theme()
df=load()

st.title("🔍 Deep Drill-down Analysis")
st.caption("Filter the whole dataset live — every chart recalculates.")

st.sidebar.header("Filters")
def ms(label,col):
    opts=sorted(df[col].dropna().unique().tolist())
    return st.sidebar.multiselect(label,opts,default=opts)
sport=ms("Current sport","Q6_CurrentSport")
persona=ms("Persona","Persona_GroundTruth")
area=ms("Area","Q2_ConvenientArea")
gender=ms("Gender","Q4_Gender")
exclude_fail=st.sidebar.checkbox("Exclude failed attention-checks",value=True)

f=df[df.Q6_CurrentSport.isin(sport)&df.Persona_GroundTruth.isin(persona)&
     df.Q2_ConvenientArea.isin(area)&df.Q4_Gender.isin(gender)]
if exclude_fail: f=f[f.Flag_FailedAttentionCheck==0]

st.markdown(f"**{len(f)} of {len(df)} respondents** ({len(f)/len(df)*100:.0f}%)")
if len(f)==0: st.warning("No respondents match — widen filters."); st.stop()

m=st.columns(4)
m[0].metric("Convert rate",f"{f.Target_LikelyToConvert.mean()*100:.0f}%")
m[1].metric("Avg join intent",f"{f.Q35_JoinIntent.mean():.1f}/5")
m[2].metric("Avg NPS",f"{f.Q36_NPS.mean():.1f}")
m[3].metric("Avg spend now",f"{f.Q10_SpendPerSession_AED.mean():.0f} AED")

c1,c2=st.columns(2)
with c1:
    d=f.Q35_JoinIntent.value_counts().sort_index()
    pdf=pd.DataFrame({"Rating":d.index.astype(str),"n":d.values})
    fig=px.bar(pdf,x="Rating",y="n",text="n",color="Rating",title="Join intent (filtered)")
    fig.update_traces(textposition="outside");fig.update_layout(showlegend=False,xaxis_title="",yaxis_title="Respondents")
    st.plotly_chart(style_fig(fig),use_container_width=True)
with c2:
    st.plotly_chart(multiselect_pct(f,"Q15_Frustration_","Frustrations with current group (filtered)",
        clean=lambda s:s.replace("NothingItsGreat","Nothing")),use_container_width=True)

c1,c2=st.columns(2)
with c1:
    st.plotly_chart(multiselect_pct(f,"Q26_Format_","Preferred session formats (filtered)"),use_container_width=True)
with c2:
    st.plotly_chart(multiselect_pct(f,"Q25_NewSlot_","Preferred new-group time slots (filtered)"),use_container_width=True)

# court grouping accuracy
st.subheader("Court grouping quality (6 players per court)")
c1,c2=st.columns([2,1])
with c1:
    cd=f.groupby("Court_Label")["FE_SkillScore"].std().dropna()
    fig=px.histogram(cd,nbins=15,title="Within-court skill spread (lower = better-matched games)",
                     color_discrete_sequence=[PALETTE[0]])
    fig.update_layout(showlegend=False,xaxis_title="Skill std-dev within court",yaxis_title="Courts")
    st.plotly_chart(style_fig(fig),use_container_width=True)
with c2:
    avg=cd.mean() if len(cd) else 0
    st.metric("Avg within-court skill spread",f"{avg:.2f}")
    insight("Skill-based queuing keeps within-court spread low, so games stay competitive — the core RallyUp promise, quantified.")

st.subheader("Filtered data")
st.dataframe(f,use_container_width=True,height=340)
st.download_button("⬇️ Download filtered CSV",f.to_csv(index=False),"rallyup_filtered.csv","text/csv")
