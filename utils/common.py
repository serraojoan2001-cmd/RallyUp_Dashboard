"""Shared data loading, theming, and helpers for the RallyUp dashboard."""
import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "survey_clean.csv")

BRAND = "#0E7C5A"      # RallyUp green
BRAND_DARK = "#0A5C43"
ACCENT = "#F5A623"     # energetic orange
TEXT = "#1C2833"
PLOTLY_TEMPLATE = "plotly_white"

# Vibrant but coherent palette on a light background
PALETTE = ["#0E7C5A","#F5A623","#2E86DE","#E74C3C","#8E44AD","#16A085",
           "#E67E22","#27AE60","#C0399B","#2980B9","#D4AC0D","#1ABC9C"]

px.defaults.template = PLOTLY_TEMPLATE
px.defaults.color_discrete_sequence = PALETTE


@st.cache_data
def load():
    return pd.read_csv(DATA)


def inject_theme():
    st.markdown(f"""
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{ background:#FFFFFF !important; }}
    [data-testid="stSidebar"] {{ background:#F2F7F5 !important; }}
    .stApp, .stMarkdown p, .stMarkdown li, label, [data-testid="stMetricLabel"] {{ color:{TEXT} !important; }}
    h1,h2,h3,h4,h5 {{ color:{BRAND_DARK} !important; }}
    [data-testid="stMetricValue"] {{ color:{BRAND} !important; }}
    [data-testid="stMetric"] {{ background:#F7FBF9 !important; border:1px solid #DDEDE6 !important;
        border-radius:10px !important; padding:12px !important; }}
    .insight {{ background:#FFF8EC; border-left:5px solid {ACCENT}; padding:12px 16px;
        border-radius:6px; margin:8px 0 16px 0; font-size:0.95rem; color:#5A4a2a; }}
    .insight b {{ color:{BRAND_DARK}; }}
    </style>
    """, unsafe_allow_html=True)


def insight(text):
    st.markdown(f'<div class="insight">💡 <b>Key insight:</b> {text}</div>', unsafe_allow_html=True)


def style_fig(fig, height=400):
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", font=dict(color=TEXT),
                      height=height, margin=dict(t=50,l=10,r=10,b=10),
                      title_font=dict(size=16, color=BRAND_DARK))
    return fig


def pct_bar(series, title, xlab="", ylab="Respondents", horizontal=False, height=380, color_each=True):
    vc = series.value_counts()
    pct = (vc/len(series)*100).round(1)
    d = pd.DataFrame({"cat":vc.index.astype(str),"n":vc.values,"pct":pct.values})
    color = "cat" if color_each else None
    if horizontal:
        d = d.sort_values("n")
        fig = px.bar(d, y="cat", x="n", text=d["pct"].astype(str)+"%", color=color, orientation="h")
        fig.update_layout(xaxis_title=ylab, yaxis_title=xlab)
    else:
        fig = px.bar(d, x="cat", y="n", text=d["pct"].astype(str)+"%", color=color)
        fig.update_layout(xaxis_title=xlab, yaxis_title=ylab)
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, title=title)
    return style_fig(fig, height)


def multiselect_pct(df, prefix, title, height=400, clean=lambda s:s):
    cols=[c for c in df.columns if c.startswith(prefix)]
    data=[{"opt":clean(c.replace(prefix,"")),"pct":round(df[c].mean()*100,1)} for c in cols]
    d=pd.DataFrame(data).sort_values("pct")
    fig=px.bar(d,y="opt",x="pct",text=d["pct"].astype(str)+"%",color="opt",orientation="h")
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False,title=title,xaxis_title="% selecting",yaxis_title="")
    return style_fig(fig,height)
