import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score,adjusted_rand_score
from scipy.spatial import ConvexHull
from utils.common import load,inject_theme,insight,style_fig,PALETTE,BRAND

st.set_page_config(page_title="Clustering",page_icon="🧩",layout="wide")
inject_theme()
df=load()

st.title("🧩 Clustering — Discovering Customer Segments")
st.caption("k-means groups respondents by behaviour and preferences. Elbow + silhouette pick the number of segments.")

FEATURES={
 "Concept appeal":"Q25_ConceptAppeal","Competitive appeal":"Q26_CompGamesAppeal",
 "Coaching appeal":"Q27_CoachingAppeal","Tournament appeal":"Q28_TournamentAppeal",
 "Price rating":"Q31_PriceRating","Frequency":"FE_FrequencyScore","Skill":"FE_SkillScore",
 "Switching cost":"FE_SwitchingCostScore","Engagement":"FE_Engagement_Score",
 "Social ties":"FE_SocialTieScore","Spend/session":"Q10_SpendPerSession_AED","Age":"Q3_Age",
}
chosen=st.multiselect("Features",list(FEATURES),default=[
    "Concept appeal","Competitive appeal","Coaching appeal","Price rating",
    "Frequency","Switching cost","Engagement","Spend/session"])
if len(chosen)<2: st.warning("Pick at least 2 features."); st.stop()
cols=[FEATURES[c] for c in chosen]
X=df[cols].fillna(df[cols].median())
Xs=StandardScaler().fit_transform(X)

ks=list(range(2,10));inertias=[];sils=[]
for k in ks:
    km=KMeans(n_clusters=k,random_state=42,n_init=10).fit(Xs)
    inertias.append(km.inertia_);sils.append(silhouette_score(Xs,km.labels_))
# elbow detection
def elbow(x,y):
    x=np.array(x,float);y=np.array(y,float)
    xn=(x-x.min())/(x.max()-x.min());yn=(y-y.min())/(y.max()-y.min())
    p1=np.array([xn[0],yn[0]]);p2=np.array([xn[-1],yn[-1]]);v=p2-p1;L=np.linalg.norm(v)
    d=[abs(v[0]*(yy-p1[1])-v[1]*(xx-p1[0]))/L for xx,yy in zip(xn,yn)]
    return x[int(np.argmax(d))]
ek=int(elbow(ks,inertias));sk=ks[int(np.argmax(sils))]

c1,c2=st.columns(2)
with c1:
    fig=go.Figure(go.Scatter(x=ks,y=inertias,mode="lines+markers",line=dict(color=BRAND,width=3),marker=dict(size=9)))
    fig.add_vline(x=ek,line_dash="dash",line_color="#E74C3C",annotation_text=f"Elbow k={ek}")
    fig.update_layout(title="Elbow method (inertia vs k)",xaxis_title="Clusters (k)",yaxis_title="Inertia")
    st.plotly_chart(style_fig(fig),use_container_width=True)
with c2:
    fig=go.Figure(go.Scatter(x=ks,y=sils,mode="lines+markers",line=dict(color="#F5A623",width=3),marker=dict(size=9)))
    fig.add_vline(x=sk,line_dash="dash",line_color="#E74C3C",annotation_text=f"Best k={sk}")
    fig.update_layout(title="Silhouette score vs k",xaxis_title="Clusters (k)",yaxis_title="Silhouette")
    st.plotly_chart(style_fig(fig),use_container_width=True)

k=st.slider("Number of clusters",2,9,ek)
km=KMeans(n_clusters=k,random_state=42,n_init=10).fit(Xs)
df2=df.copy();df2["Cluster"]=["Segment "+str(c+1) for c in km.labels_]
sil=silhouette_score(Xs,km.labels_);ari=adjusted_rand_score(df["Persona_GroundTruth"],km.labels_)
m=st.columns(3)
m[0].metric("Silhouette",f"{sil:.2f}");m[1].metric("Match to known personas (ARI)",f"{ari:.2f}");m[2].metric("Segments",k)

# map
pca=PCA(2,random_state=42);xy=pca.fit_transform(Xs);ve=pca.explained_variance_ratio_
pdf=pd.DataFrame({"PC1":xy[:,0],"PC2":xy[:,1],"Cluster":df2["Cluster"],
                  "Intent":df["Q35_JoinIntent"],"Spend":df["Q10_SpendPerSession_AED"]})
names=sorted(pdf["Cluster"].unique());cmap={c:PALETTE[i%len(PALETTE)] for i,c in enumerate(names)}
fig=go.Figure()
for c in names:
    s=pdf[pdf.Cluster==c]
    if len(s)>=3:
        try:
            h=ConvexHull(s[["PC1","PC2"]].values);v=s[["PC1","PC2"]].values[h.vertices]
            v=np.vstack([v,v[0]])
            fig.add_trace(go.Scatter(x=v[:,0],y=v[:,1],fill="toself",fillcolor=cmap[c],opacity=.12,
                                     line=dict(color=cmap[c],width=1),showlegend=False,hoverinfo="skip"))
        except Exception: pass
for c in names:
    s=pdf[pdf.Cluster==c]
    fig.add_trace(go.Scatter(x=s.PC1,y=s.PC2,mode="markers",name=c,
        marker=dict(size=9,color=cmap[c],opacity=.8,line=dict(width=.5,color="white")),
        customdata=s[["Intent","Spend"]],
        hovertemplate=f"<b>{c}</b><br>Intent %{{customdata[0]}}<br>Spend %{{customdata[1]}} AED<extra></extra>"))
cent=pdf.groupby("Cluster")[["PC1","PC2"]].mean()
fig.add_trace(go.Scatter(x=cent.PC1,y=cent.PC2,mode="markers+text",marker=dict(size=20,color="black",symbol="x"),
    text=[c.replace("Segment ","S") for c in cent.index],textposition="top center",
    textfont=dict(color="black",size=13),showlegend=False,hoverinfo="skip"))
fig.update_layout(title=f"Customer segments (PCA — {(ve[0]+ve[1])*100:.0f}% of variance shown)",
                  xaxis_title=f"PC1 ({ve[0]*100:.0f}%)",yaxis_title=f"PC2 ({ve[1]*100:.0f}%)",
                  legend=dict(orientation="h",y=1.02))
st.plotly_chart(style_fig(fig,560),use_container_width=True)

prof=df2.groupby("Cluster")[cols].mean().round(2);prof.columns=chosen
st.markdown("##### Segment profiles (average of each feature)")
# Use pandas' built-in bar styling (HTML/CSS based, no matplotlib dependency)
try:
    styled=prof.style.bar(color="#8FD4B8", axis=0).format("{:.2f}")
    st.dataframe(styled,use_container_width=True)
except Exception:
    st.dataframe(prof,use_container_width=True)

# find highest-intent segment
seg_intent=df2.groupby("Cluster")["Q35_JoinIntent"].mean().round(2).sort_values(ascending=False)
best=seg_intent.index[0]
insight(f"The elbow suggests <b>{ek} segments</b>. <b>{best}</b> shows the highest join intent "
        f"({seg_intent.iloc[0]}/5) — this is your primary launch target segment. The clustering recovers the "
        f"underlying personas reasonably (ARI {ari:.2f}).")
