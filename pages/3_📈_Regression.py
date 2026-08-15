import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score,mean_absolute_error
from utils.common import load,inject_theme,insight,style_fig,BRAND

st.set_page_config(page_title="Regression",page_icon="📈",layout="wide")
inject_theme()
df=load()

st.title("📈 Regression — What Drives the Numbers")
st.caption("Quantifies how each factor moves a numeric outcome.")

TARGETS={"Commitment (sessions/week)":"FE_CommitScore","Willingness/price rating":"Q31_PriceRating",
         "NPS (0-10)":"Q36_NPS","Join intent (1-5)":"Q35_JoinIntent",
         "Current spend/session (AED)":"Q10_SpendPerSession_AED"}
FEATURES={"Concept appeal":"Q25_ConceptAppeal","Competitive appeal":"Q26_CompGamesAppeal",
 "Coaching appeal":"Q27_CoachingAppeal","Tournament appeal":"Q28_TournamentAppeal",
 "Frequency":"FE_FrequencyScore","Skill":"FE_SkillScore","Switching cost":"FE_SwitchingCostScore",
 "Social ties":"FE_SocialTieScore","Frustration count":"FE_FrustrationCount",
 "Engagement":"FE_Engagement_Score","Age":"Q3_Age","Is switcher":"FE_IsSwitcher"}

c1,c2=st.columns(2)
with c1: tgt=st.selectbox("Predict (target)",list(TARGETS))
with c2:
    feats=st.multiselect("Predictors",[f for f in FEATURES if FEATURES[f]!=TARGETS[tgt]],
        default=[f for f in ["Concept appeal","Competitive appeal","Coaching appeal","Frequency","Switching cost","Frustration count"] if FEATURES[f]!=TARGETS[tgt]])
if len(feats)<2: st.warning("Pick 2+ predictors."); st.stop()

tcol=TARGETS[tgt];fcols=[FEATURES[f] for f in feats]
X=df[fcols].fillna(df[fcols].median());y=df[tcol].fillna(df[tcol].median())
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42)
sc=StandardScaler();Xtr_s=sc.fit_transform(Xtr);Xte_s=sc.transform(Xte)
model=LinearRegression().fit(Xtr_s,ytr);pred=model.predict(Xte_s)
r2=r2_score(yte,pred);mae=mean_absolute_error(yte,pred)
m=st.columns(3)
m[0].metric("R² (variance explained)",f"{r2*100:.0f}%");m[1].metric("Mean abs error",f"{mae:.2f}");m[2].metric("n",len(df))

c1,c2=st.columns(2)
with c1:
    pdf=pd.DataFrame({"Actual":yte,"Predicted":pred})
    fig=px.scatter(pdf,x="Actual",y="Predicted",opacity=.6,color_discrete_sequence=[BRAND],title="Predicted vs actual")
    lo,hi=pdf.Actual.min(),pdf.Actual.max()
    fig.add_shape(type="line",x0=lo,y0=lo,x1=hi,y1=hi,line=dict(color="gray",dash="dash"))
    st.plotly_chart(style_fig(fig),use_container_width=True)
with c2:
    coefs=pd.Series(model.coef_,index=feats).sort_values()
    colors=["#E74C3C" if v<0 else BRAND for v in coefs.values]
    fig=px.bar(x=coefs.values,y=coefs.index,orientation="h",title="Standardised coefficients (effect size)")
    fig.update_traces(marker_color=colors,text=[f"{v:+.2f}" for v in coefs.values],textposition="outside")
    fig.update_layout(xaxis_title=f"Effect on {tgt}",yaxis_title="")
    st.plotly_chart(style_fig(fig),use_container_width=True)

tp=coefs.sort_values(ascending=False).index[0];tn=coefs.sort_values().index[0]
insight(f"For <b>{tgt}</b>, the strongest positive driver is <b>{tp}</b> and the strongest drag is <b>{tn}</b>. "
        f"The model explains <b>{r2*100:.0f}%</b> of the variation — the rest is individual circumstance the survey can't capture.")
