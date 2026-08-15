import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from utils.common import load,inject_theme,insight,style_fig,multiselect_pct,PALETTE,BRAND,ACCENT

st.set_page_config(page_title="Marketing",page_icon="📣",layout="wide")
inject_theme()
df=load()
n=len(df)

st.title("📣 Marketing Analysis — How RallyUp Wins")
st.caption("Positioning, loyalty, and the offers most likely to move players.")

# NPS
c1,c2=st.columns([1,2])
with c1:
    nc=df["FE_NPS_Category"].value_counts()
    fig=px.pie(names=nc.index,values=nc.values,hole=.5,title="NPS breakdown",
               color=nc.index,color_discrete_map={"Promoter":"#27AE60","Passive":"#F5A623","Detractor":"#E74C3C"})
    fig.update_traces(textinfo="percent+label")
    st.plotly_chart(style_fig(fig,360),use_container_width=True)
with c2:
    nps=(df.FE_NPS_Category.eq("Promoter").mean()-df.FE_NPS_Category.eq("Detractor").mean())*100
    st.metric("Net Promoter Score",f"{nps:.0f}")
    st.markdown(f"""
- **Promoters** are your referral engine — build a bring-a-friend offer around them.
- **Detractors** — check their frustrations before spending to win them back.
""")
    insight(f"An NPS of <b>{nps:.0f}</b> from a pre-launch concept is a strong signal — word-of-mouth can be a "
            f"primary acquisition channel, not an afterthought.")

# competitive positioning: cost & accessibility perception (switchers only)
sw=df[df.FE_IsSwitcher==1]
c1,c2=st.columns(2)
with c1:
    d=sw["Q19_BadmintonCostVsCurrent"].value_counts().reindex(
        ["Much cheaper","Somewhat cheaper","About the same","More expensive","Not sure"]).fillna(0).reset_index()
    d.columns=["Response","n"]
    fig=px.bar(d,x="Response",y="n",color="Response",title="Switchers: badminton cost vs their current sport")
    fig.update_layout(showlegend=False,xaxis_title="",yaxis_title="Respondents")
    st.plotly_chart(style_fig(fig),use_container_width=True)
with c2:
    d=sw["Q20_BadmintonAccessVsCurrent"].value_counts().reindex(
        ["Much more accessible","Somewhat more","About the same","Less accessible","Not sure"]).fillna(0).reset_index()
    d.columns=["Response","n"]
    fig=px.bar(d,x="Response",y="n",color="Response",title="Switchers: badminton accessibility vs current sport")
    fig.update_layout(showlegend=False,xaxis_title="",yaxis_title="Respondents")
    st.plotly_chart(style_fig(fig),use_container_width=True)

cheaper=sw["Q19_BadmintonCostVsCurrent"].isin(["Much cheaper","Somewhat cheaper"]).mean()*100
access=sw["Q20_BadmintonAccessVsCurrent"].isin(["Much more accessible","Somewhat more"]).mean()*100
insight(f"Among switchers, <b>{cheaper:.0f}%</b> see badminton as cheaper and <b>{access:.0f}%</b> as more accessible "
        f"than their current sport — both pillars of RallyUp's positioning are validated by the target audience, not just assumed.")

# what would make them switch + top single incentive
c1,c2=st.columns(2)
with c1:
    st.plotly_chart(multiselect_pct(df,"Q22_SwitchDriver_","What would make players try/add badminton",430,
        clean=lambda s:s.replace("NothingWouldSwitch","Nothing")),use_container_width=True)
with c2:
    d=df["Q30_TopIncentive"].value_counts().sort_values().reset_index()
    d.columns=["Incentive","n"]
    fig=px.bar(d,y="Incentive",x="n",orientation="h",color="Incentive",text="n",
               title="Single most influential reason to join")
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False,yaxis_title="",xaxis_title="Respondents")
    st.plotly_chart(style_fig(fig,430),use_container_width=True)

# motivations
st.plotly_chart(multiselect_pct(df,"Q9_Motivation_","Why respondents play racket sport (motivations)",380),
                use_container_width=True)

# offers table
sub=(df.Q33_PayPreference.eq("Monthly package").mean()*100)
pps=(df.Q33_PayPreference.eq("Pay-per-session").mean()*100)
top_driver=[c for c in df.columns if c.startswith("Q22_SwitchDriver_")]
md=pd.Series({c.replace("Q22_SwitchDriver_",""):df[c].mean() for c in top_driver}).drop("NothingWouldSwitch",errors="ignore")
top_sw=md.idxmax()
st.subheader("💡 Data-driven offer ideas")
st.markdown(f"""
| Signal in the data | Suggested offer |
|---|---|
| **{cheaper:.0f}%** of switchers see badminton as cheaper | Lead ads with a direct price comparison ("play for 25 AED, not 70") |
| **{md.get('FreeFirstSession',0)*100:.0f}%** want a free first session | Free/discounted trial session as the primary conversion hook |
| **"{top_sw}"** is the top switch driver | Build the headline offer around this specifically |
| **{sub:.0f}%** prefer a monthly package | Promote a discounted monthly plan for cash-flow predictability |
| Strong NPS ({nps:.0f}) | Referral reward — both parties get a discounted session |
""")
