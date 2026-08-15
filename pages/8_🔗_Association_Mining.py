import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from mlxtend.frequent_patterns import apriori, association_rules
from utils.common import load, inject_theme, insight, style_fig, PALETTE, BRAND, ACCENT

st.set_page_config(page_title="Association Mining", page_icon="🔗", layout="wide")
inject_theme()
df = load()

st.title("🔗 Association Rule Mining")
st.caption("Which motivations, frustrations, switch-drivers, and preferences travel together — and which combinations "
           "point to conversion. Run with the Apriori algorithm across several factor domains.")

# ---- build a clean, readable basket ----
def clean(name):
    return name

basket = pd.DataFrame(index=df.index)
label_map = [
    ("Q9_Motivation_", "Motive"),
    ("Q15_Frustration_", "Frustration"),
    ("Q22_SwitchDriver_", "Wants"),
    ("Q26_Format_", "Format"),
    ("Q25_NewSlot_", "Slot"),
]
for prefix, tag in label_map:
    for c in [c for c in df.columns if c.startswith(prefix)]:
        nm = c.replace(prefix, "")
        basket[f"{tag}: {nm}"] = df[c].astype(bool)

# outcome + trait flags
basket["Likely to convert"] = df["Target_LikelyToConvert"].astype(bool)
basket["High price value"]  = (df["Q31_PriceRating"] >= 4)
basket["Sees RallyUp cheaper"] = (df["FE_RallyUpCheaperThanCurrent"] == 1)
basket["Is a switcher"] = (df["FE_IsSwitcher"] == 1)
basket["Competitive-minded"] = (df["Q26_CompGamesAppeal"] >= 4)
basket["Coaching-keen"] = (df["Q27_CoachingAppeal"] >= 4)
basket["Low switching cost"] = (df["FE_SwitchingCostScore"] <= 2)
basket["Promoter"] = (df["FE_NPS_Category"] == "Promoter")

st.divider()
c1, c2, c3 = st.columns(3)
with c1: min_sup = st.slider("Minimum support", 0.03, 0.4, 0.08, 0.01,
                             help="Minimum share of respondents showing the combination")
with c2: min_conf = st.slider("Minimum confidence", 0.1, 1.0, 0.55, 0.05,
                              help="If the 'if' side holds, how often the 'then' side follows")
with c3: min_lift = st.slider("Minimum lift", 1.0, 4.0, 1.15, 0.05,
                              help="How much more than chance the combination occurs")

freq = apriori(basket, min_support=min_sup, use_colnames=True)
if freq.empty:
    st.warning("No frequent itemsets at this support — lower the minimum support slider.")
    st.stop()
rules = association_rules(freq, metric="confidence", min_threshold=min_conf)
rules = rules[rules["lift"] >= min_lift].sort_values("lift", ascending=False).reset_index(drop=True)

st.metric("Rules discovered", len(rules))
if rules.empty:
    st.warning("No rules meet these thresholds — lower confidence or lift.")
    st.stop()

def as_text(s):
    return ", ".join(list(s))

# ===== GRAPH 1: most common individual items =====
st.markdown("### 1. Most common traits (single-item support)")
singles = freq[freq["itemsets"].apply(lambda x: len(x) == 1)].copy()
singles["item"] = singles["itemsets"].apply(lambda x: list(x)[0])
singles["support_pct"] = (singles["support"] * 100).round(1)
top = singles.sort_values("support_pct").tail(15)
fig = px.bar(top, y="item", x="support_pct", text=top["support_pct"].astype(str) + "%",
             color="item", orientation="h", title="Top traits by prevalence")
fig.update_traces(textposition="outside")
fig.update_layout(showlegend=False, xaxis_title="% of respondents", yaxis_title="")
st.plotly_chart(style_fig(fig, 520), use_container_width=True)

# ===== GRAPH 2: scatter support vs confidence, size/colour = lift =====
st.markdown("### 2. Rule landscape — support × confidence × lift")
rp = rules.copy()
rp["rule"] = rp.apply(lambda r: as_text(r["antecedents"]) + " → " + as_text(r["consequents"]), axis=1)
fig = px.scatter(rp, x="support", y="confidence", size="lift", color="lift",
                 hover_name="rule", color_continuous_scale="Viridis", size_max=26,
                 title="Every rule at a glance (top-right = common & reliable)")
fig.update_layout(xaxis_title="Support", yaxis_title="Confidence",
                  xaxis_tickformat=".0%", yaxis_tickformat=".0%")
st.plotly_chart(style_fig(fig, 460), use_container_width=True)

# ===== GRAPH 3: strongest rules by lift =====
st.markdown("### 3. Strongest rules by lift")
tr = rules.head(15).copy()
tr["rule"] = tr.apply(lambda r: as_text(r["antecedents"]) + "  →  " + as_text(r["consequents"]), axis=1)
tr["lift_r"] = tr["lift"].round(2)
fig = px.bar(tr.sort_values("lift_r"), y="rule", x="lift_r",
             text=tr.sort_values("lift_r")["lift_r"].astype(str) + "x",
             color="rule", orientation="h", title="Highest-lift associations")
fig.update_traces(textposition="outside")
fig.update_layout(showlegend=False, xaxis_title="Lift (1 = independent)", yaxis_title="")
st.plotly_chart(style_fig(fig, 560), use_container_width=True)

# ===== GRAPH 4: pairwise lift heatmap of top items =====
st.markdown("### 4. Pairwise co-occurrence strength")
items = top["item"].tail(10).tolist()
mat = pd.DataFrame(index=items, columns=items, dtype=float)
for a in items:
    for b in items:
        if a == b:
            mat.loc[a, b] = np.nan; continue
        pa, pb = basket[a].mean(), basket[b].mean()
        pab = (basket[a] & basket[b]).mean()
        mat.loc[a, b] = round(pab / (pa * pb), 2) if pa > 0 and pb > 0 else np.nan
fig = px.imshow(mat, text_auto=True, color_continuous_scale="RdBu",
                color_continuous_midpoint=1, aspect="auto",
                title="Lift between top traits (red = co-occur, blue = avoid each other)")
st.plotly_chart(style_fig(fig, 560), use_container_width=True)

# ===== GRAPH 5: rules that specifically PREDICT conversion =====
st.markdown("### 5. What predicts conversion (rules ending in 'Likely to convert')")
conv_rules = rules[rules["consequents"].apply(lambda x: "Likely to convert" in x)].copy()
if conv_rules.empty:
    st.info("No rules point to conversion at these thresholds — lower minimum confidence to surface them.")
else:
    conv_rules["antecedent"] = conv_rules["antecedents"].apply(as_text)
    conv_rules["conf_pct"] = (conv_rules["confidence"] * 100).round(1)
    conv_rules = conv_rules.sort_values("lift", ascending=False).head(12)
    fig = px.bar(conv_rules.sort_values("conf_pct"), y="antecedent", x="conf_pct",
                 text=conv_rules.sort_values("conf_pct")["conf_pct"].astype(str) + "%",
                 color="lift", color_continuous_scale="Greens", orientation="h",
                 title="Trait combinations → likely to convert (bar = confidence, colour = lift)")
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_title="Confidence of converting", yaxis_title="")
    st.plotly_chart(style_fig(fig, 480), use_container_width=True)

    best = conv_rules.iloc[0]
    insight(f"Prospects who show <b>{as_text(best['antecedents'])}</b> convert "
            f"<b>{best['confidence']*100:.0f}%</b> of the time — <b>{best['lift']:.1f}×</b> more than average. "
            f"This is a precise, high-yield targeting rule for acquisition.")

# ===== full table =====
st.markdown("### Full rules table")
show = rules.copy()
show["Antecedent"] = show["antecedents"].apply(as_text)
show["Consequent"] = show["consequents"].apply(as_text)
show["Support %"] = (show["support"] * 100).round(1)
show["Confidence %"] = (show["confidence"] * 100).round(1)
show["Lift"] = show["lift"].round(2)
st.dataframe(show[["Antecedent", "Consequent", "Support %", "Confidence %", "Lift"]],
             use_container_width=True, height=340)
st.caption("**Support** = share of all respondents with the combination · **Confidence** = P(then | if) · "
           "**Lift** = how many times more likely than chance (2.0 = twice as likely as coincidence).")
