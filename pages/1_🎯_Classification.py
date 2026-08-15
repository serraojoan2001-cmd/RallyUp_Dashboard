import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
                             confusion_matrix,roc_curve,auc)
from utils.common import load,inject_theme,insight,style_fig,PALETTE,BRAND,ACCENT

st.set_page_config(page_title="Classification",page_icon="🎯",layout="wide")
inject_theme()
df=load()

st.title("🎯 Classification — Who Converts to RallyUp?")
st.caption("Target: **likely to convert** = join intent 4–5/5 AND open to adding badminton.")

FEATURES={
 "Concept appeal":"Q25_ConceptAppeal","Competitive-games appeal":"Q26_CompGamesAppeal",
 "Coaching appeal":"Q27_CoachingAppeal","Tournament appeal":"Q28_TournamentAppeal",
 "Price rating":"Q31_PriceRating","Play frequency":"FE_FrequencyScore",
 "Skill level":"FE_SkillScore","Switching cost":"FE_SwitchingCostScore",
 "Engagement score":"FE_Engagement_Score","Incentive appeal (avg)":"FE_IncentiveAppeal_Avg",
 "Switch-driver count":"FE_SwitchDriverCount","Frustration count":"FE_FrustrationCount",
 "Social ties":"FE_SocialTieScore","RallyUp cheaper?":"FE_RallyUpCheaperThanCurrent",
 "Is a switcher":"FE_IsSwitcher","Age":"Q3_Age",
}
c1,c2=st.columns([3,1])
with c1:
    chosen=st.multiselect("Predictors",list(FEATURES),default=[
        "Concept appeal","Competitive-games appeal","Price rating","Switching cost",
        "Engagement score","Frustration count","Is a switcher","RallyUp cheaper?"])
with c2:
    model_name=st.selectbox("Model",["Random Forest","Logistic Regression","Decision Tree"])

cols=[FEATURES[c] for c in chosen]
X=df[cols].fillna(df[cols].median()); y=df["Target_LikelyToConvert"]
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)

if model_name=="Logistic Regression":
    sc=StandardScaler(); Xtr_s=sc.fit_transform(Xtr); Xte_s=sc.transform(Xte)
    model=LogisticRegression(max_iter=1000).fit(Xtr_s,ytr)
    proba=model.predict_proba(Xte_s)[:,1]; pred=model.predict(Xte_s)
    imp=pd.Series(np.abs(model.coef_[0]),index=chosen)
elif model_name=="Decision Tree":
    model=DecisionTreeClassifier(max_depth=4,random_state=42).fit(Xtr,ytr)
    proba=model.predict_proba(Xte)[:,1]; pred=model.predict(Xte)
    imp=pd.Series(model.feature_importances_,index=chosen)
else:
    model=RandomForestClassifier(n_estimators=250,max_depth=7,random_state=42).fit(Xtr,ytr)
    proba=model.predict_proba(Xte)[:,1]; pred=model.predict(Xte)
    imp=pd.Series(model.feature_importances_,index=chosen)

acc=accuracy_score(yte,pred);pr=precision_score(yte,pred,zero_division=0)
rc=recall_score(yte,pred,zero_division=0);f1=f1_score(yte,pred,zero_division=0)
m=st.columns(4)
m[0].metric("Accuracy",f"{acc*100:.1f}%");m[1].metric("Precision",f"{pr*100:.1f}%")
m[2].metric("Recall",f"{rc*100:.1f}%");m[3].metric("F1",f"{f1*100:.1f}%")

col1,col2=st.columns(2)
with col1:
    cm=confusion_matrix(yte,pred)
    fig=px.imshow(cm,text_auto=True,x=["Won't convert","Will convert"],
                  y=["Won't convert","Will convert"],color_continuous_scale="Greens",title="Confusion matrix")
    fig.update_layout(xaxis_title="Predicted",yaxis_title="Actual")
    st.plotly_chart(style_fig(fig),use_container_width=True)
with col2:
    fpr,tpr,_=roc_curve(yte,proba);a=auc(fpr,tpr)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",line=dict(color=BRAND,width=3),name=f"ROC (AUC={a:.2f})"))
    fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",line=dict(color="gray",dash="dash"),name="Random"))
    fig.update_layout(title="ROC curve",xaxis_title="False positive rate",yaxis_title="True positive rate",
                      legend=dict(x=.4,y=.1))
    st.plotly_chart(style_fig(fig),use_container_width=True)

imp=(imp/imp.sum()*100).sort_values()
pdf=pd.DataFrame({"Feature":imp.index,"Importance":imp.values.round(1)})
fig=px.bar(pdf,y="Feature",x="Importance",text=pdf["Importance"].astype(str)+"%",
           color="Feature",orientation="h",title="What drives conversion (feature importance)")
fig.update_traces(textposition="outside");fig.update_layout(showlegend=False,xaxis_title="Relative importance")
st.plotly_chart(style_fig(fig,430),use_container_width=True)

top=imp.sort_values(ascending=False).index[0]
insight(f"The model predicts conversion with <b>{acc*100:.0f}% accuracy</b> (AUC {a:.2f}). "
        f"<b>{top}</b> is the strongest single driver — focus acquisition on prospects who score high there.")

st.subheader("🔮 Live predictor — test a prospect")
inp={}
cc=st.columns(min(4,len(chosen)))
for i,lab in enumerate(chosen):
    col=FEATURES[lab]; lo,hi=float(df[col].min()),float(df[col].max());md=float(df[col].median())
    with cc[i%len(cc)]:
        inp[lab]=st.slider(lab,lo,hi,md,key=f"p_{lab}")
Xnew=pd.DataFrame([[inp[l] for l in chosen]],columns=cols)
if model_name=="Logistic Regression":
    p=model.predict_proba(sc.transform(Xnew))[0,1]
else:
    p=model.predict_proba(Xnew)[0,1]
st.metric("Predicted probability this prospect converts",f"{p*100:.0f}%")
st.progress(float(np.clip(p,0,1)))
