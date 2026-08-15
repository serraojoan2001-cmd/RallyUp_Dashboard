import streamlit as st
import pandas as pd
import plotly.express as px
from utils.common import load, inject_theme, insight, style_fig, pct_bar, PALETTE, BRAND, ACCENT

st.set_page_config(page_title="RallyUp Analytics", page_icon="🏸", layout="wide")
inject_theme()
df = load()
n=len(df)

st.title("🏸 RallyUp — Badminton Matchmaking Analytics")
st.caption("Competitive games, fun environment, no partner-hunting. Primary research across the Sharjah–Karama corridor. "
           "Use the sidebar to explore each analysis module.")

st.info("**About this data:** 500 survey responses (synthetic pilot data modelling typical Dubai residents), cleaned "
        "and feature-engineered. Replace `data/survey_clean.csv` with real responses and every page recalculates.", icon="ℹ️")

conv=df["Target_LikelyToConvert"].mean()*100
switchers=df["FE_IsSwitcher"].mean()*100
sw_conv=df[df.FE_IsSwitcher==1]["Target_LikelyToConvert"].mean()*100
promoters=(df.FE_NPS_Category=="Promoter").mean()*100
cheaper=df["FE_RallyUpCheaperThanCurrent"].mean()*100

st.subheader("Executive overview")
c=st.columns(5)
c[0].metric("Respondents", n)
c[1].metric("Likely to convert", f"{conv:.0f}%")
c[2].metric("From other racket sports", f"{switchers:.0f}%")
c[3].metric("Switchers likely to convert", f"{sw_conv:.0f}%")
c[4].metric("Say RallyUp is cheaper", f"{cheaper:.0f}%")

insight(f"<b>{conv:.0f}%</b> of respondents are likely to convert, and among players coming from padel/tennis/squash "
        f"specifically, <b>{sw_conv:.0f}%</b> are convertible — confirming the core thesis that badminton's lower cost "
        f"and accessibility can pull players from pricier racket sports.")

col1,col2=st.columns(2)
with col1:
    d=df["Q35_JoinIntent"].value_counts().sort_index()
    pct=(d/n*100).round(1)
    pdf=pd.DataFrame({"Rating":d.index.astype(str),"n":d.values,"pct":pct.values})
    fig=px.bar(pdf,x="Rating",y="n",text=pdf["pct"].astype(str)+"%",color="Rating")
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False,title="Join intent (1 = very unlikely, 5 = very likely)",
                      xaxis_title="",yaxis_title="Respondents")
    st.plotly_chart(style_fig(fig),use_container_width=True)
with col2:
    seg=df["Persona_GroundTruth"].value_counts()
    fig=px.pie(names=seg.index,values=seg.values,hole=.45,title="Customer persona mix")
    fig.update_traces(textinfo="percent+label",textfont_size=11,marker=dict(line=dict(color="white",width=2)))
    st.plotly_chart(style_fig(fig),use_container_width=True)

col3,col4=st.columns(2)
with col3:
    st.plotly_chart(pct_bar(df["Q6_CurrentSport"],"Current racket sport of respondents",horizontal=True),use_container_width=True)
with col4:
    # competitive positioning: cost per session RallyUp vs other sports
    rally=25
    means=df.groupby("Q6_CurrentSport")["Q10_SpendPerSession_AED"].mean().round(0).sort_values()
    pdf=pd.DataFrame({"Sport":means.index,"Spend":means.values})
    fig=px.bar(pdf,x="Sport",y="Spend",text=pdf["Spend"].astype(int),color="Sport")
    fig.add_hline(y=rally,line_dash="dash",line_color=ACCENT,
                  annotation_text="RallyUp: 25 AED",annotation_position="top left")
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False,title="Avg spend per session by sport vs RallyUp price",
                      xaxis_title="",yaxis_title="AED per session")
    st.plotly_chart(style_fig(fig),use_container_width=True)

insight(f"RallyUp's <b>25 AED</b> session price sits well below what padel and tennis players currently pay per session — "
        f"the clearest competitive wedge in the data. This is the single strongest message to lead marketing with.")

st.subheader("What's on each page")
st.markdown("""
- **Classification** — who converts, and the model that predicts it (with a live what-if tool)
- **Clustering** — natural customer segments discovered from behaviour, with elbow-method validation
- **Regression** — what drives willingness to pay, commitment, and NPS
- **Association Mining** — which traits and preferences travel together, and which predict conversion
- **Geographic** — demand by area across the Sharjah–Karama corridor, mapped
- **Marketing** — positioning, NPS, offers, and how RallyUp beats competitors
- **Persona & Predictive** — profile cards and a forward-looking conversion read
- **Deep drill-down** — filter the whole dataset live
""")
