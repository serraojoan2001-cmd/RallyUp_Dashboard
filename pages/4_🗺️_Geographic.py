import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from utils.common import load,inject_theme,insight,style_fig,PALETTE,BRAND

st.set_page_config(page_title="Geographic",page_icon="🗺️",layout="wide")
inject_theme()
df=load()

st.title("🗺️ Geographic Analysis — Sharjah to Karama")
st.caption("Where demand concentrates across the corridor, so launch locations follow the data.")

g=df.groupby("Q2_ConvenientArea").agg(
    Respondents=("RespondentID","count"),
    ConvertRate=("Target_LikelyToConvert","mean"),
    AvgIntent=("Q35_JoinIntent","mean"),
    AvgSpend=("Q10_SpendPerSession_AED","mean"),
    Lat=("Lat","mean"),Lon=("Lon","mean")).reset_index()
g["ConvertRate"]=(g["ConvertRate"]*100).round(0)
g["AvgIntent"]=g["AvgIntent"].round(2)
g["AvgSpend"]=g["AvgSpend"].round(0)

# bubble map
fig=px.scatter_map(g,lat="Lat",lon="Lon",size="Respondents",color="ConvertRate",
    hover_name="Q2_ConvenientArea",hover_data={"Lat":False,"Lon":False,"Respondents":True,
    "ConvertRate":True,"AvgIntent":True,"AvgSpend":True},
    color_continuous_scale="YlGn",size_max=40,zoom=10,
    map_style="carto-positron",title="Demand by area (bubble size = respondents, colour = % likely to convert)")
fig.update_layout(height=520,margin=dict(t=50,l=0,r=0,b=0),paper_bgcolor="white",
                  title_font=dict(size=16,color="#0A5C43"))
st.plotly_chart(fig,use_container_width=True)

c1,c2=st.columns(2)
with c1:
    d=g.sort_values("Respondents")
    fig=px.bar(d,y="Q2_ConvenientArea",x="Respondents",text="Respondents",color="Q2_ConvenientArea",
               orientation="h",title="Respondents by area (market size)")
    fig.update_traces(textposition="outside");fig.update_layout(showlegend=False,yaxis_title="",xaxis_title="Respondents")
    st.plotly_chart(style_fig(fig,460),use_container_width=True)
with c2:
    d=g.sort_values("ConvertRate")
    fig=px.bar(d,y="Q2_ConvenientArea",x="ConvertRate",text=d["ConvertRate"].astype(int).astype(str)+"%",
               color="ConvertRate",color_continuous_scale="YlGn",orientation="h",
               title="Conversion likelihood by area")
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False,yaxis_title="",xaxis_title="% likely to convert",coloraxis_showscale=False)
    st.plotly_chart(style_fig(fig,460),use_container_width=True)

# opportunity score = respondents * convert rate
g["OpportunityScore"]=(g["Respondents"]*g["ConvertRate"]/100).round(0)
d=g.sort_values("OpportunityScore",ascending=False)
fig=px.bar(d,x="Q2_ConvenientArea",y="OpportunityScore",text="OpportunityScore",color="Q2_ConvenientArea",
           title="Launch-priority score by area (market size × conversion likelihood)")
fig.update_traces(textposition="outside")
fig.update_layout(showlegend=False,xaxis_title="",yaxis_title="Opportunity score")
st.plotly_chart(style_fig(fig,420),use_container_width=True)

top=d.iloc[0];top3=", ".join(d["Q2_ConvenientArea"].head(3))
insight(f"<b>{top['Q2_ConvenientArea']}</b> is the strongest single launch location (highest combination of demand "
        f"and conversion likelihood). Your first three courts should target: <b>{top3}</b>.")
st.dataframe(g[["Q2_ConvenientArea","Respondents","ConvertRate","AvgIntent","AvgSpend","OpportunityScore"]]
             .sort_values("OpportunityScore",ascending=False),use_container_width=True,hide_index=True)
