"""
Feature engineering / cleaning pass for the RallyUp dataset.
Produces a clean CSV with clearly-named derived columns the dashboard uses.
Every cleaning action is applied to a copy and flagged so it's visible.
"""
import numpy as np
import pandas as pd

df = pd.read_csv('/home/claude/rallyup_survey_raw.csv')
n0 = len(df)
audit = []

# ---------------------------------------------------------------
# 1. Drop exact/near duplicates (keep first)
# ---------------------------------------------------------------
before = len(df)
df = df.drop_duplicates(subset=[c for c in df.columns if c not in ('RespondentID',)], keep='first').reset_index(drop=True)
audit.append(('Duplicate rows removed', before-len(df)))

# ---------------------------------------------------------------
# 2. Flag & handle attention-check failures (keep, but flag)
# ---------------------------------------------------------------
df['Flag_FailedAttentionCheck'] = (df['Q37_AttentionCheck']!='Neutral').astype(int)
audit.append(('Attention-check failures flagged', int(df['Flag_FailedAttentionCheck'].sum())))

# ---------------------------------------------------------------
# 3. Clean impossible ages -> set to NaN, then impute median
# ---------------------------------------------------------------
bad_age = (df['Q3_Age']<12)|(df['Q3_Age']>80)
df.loc[bad_age,'Q3_Age']=np.nan
audit.append(('Impossible ages nulled', int(bad_age.sum())))
age_median = df['Q3_Age'].median()
df['Flag_AgeImputed']=df['Q3_Age'].isna().astype(int)
df['Q3_Age']=df['Q3_Age'].fillna(age_median).round(0).astype(int)

# ---------------------------------------------------------------
# 4. Cap spend outliers (winsorize at 99th pct) + impute missing
# ---------------------------------------------------------------
cap = df['Q10_SpendPerSession_AED'].quantile(0.99)
df['Flag_SpendCapped']=(df['Q10_SpendPerSession_AED']>cap).astype(int)
df['Q10_SpendPerSession_AED']=df['Q10_SpendPerSession_AED'].clip(upper=cap)
for col in ['Q10_SpendPerSession_AED','Q11_SpendMonthlyOther_AED']:
    df[f'Flag_{col}_Imputed']=df[col].isna().astype(int)
    df[col]=df[col].fillna(df[col].median()).round(0)
audit.append(('Spend values capped at 99th pct', int(df['Flag_SpendCapped'].sum())))

# ---------------------------------------------------------------
# 5. Ordinal encodings (clean numeric versions for modelling)
# ---------------------------------------------------------------
freq_map={'Rarely':0,'A few times a month':1,'Once a week':2,'2-3x/week':3,'4-6x/week':4,'Daily':5}
df['FE_FrequencyScore']=df['Q8_Frequency'].map(freq_map)
skill_map={'Never/just starting':0,'Casual':1,'Intermediate':2,'Advanced':3}
df['FE_SkillScore']=df['Q23_BadmintonSkill'].map(skill_map)
commit_map={'0':0,'1':1,'2':2,'3+':3}
df['FE_CommitScore']=df['Q34_CommitSessionsPerWeek'].map(commit_map)
ties_map={'Play alone':0,'Weak':1,'Somewhat':2,'Very strong':3}
df['FE_SocialTieScore']=df['Q13_SocialTies'].map(ties_map)

# ---------------------------------------------------------------
# 6. Composite engineered scores (clearly named)
# ---------------------------------------------------------------
df['FE_IncentiveAppeal_Avg']=df[['Q26_CompGamesAppeal','Q27_CoachingAppeal','Q28_TournamentAppeal']].mean(axis=1).round(2)
df['FE_Engagement_Score']=df[['Q25_ConceptAppeal','Q35_JoinIntent','FE_IncentiveAppeal_Avg']].mean(axis=1).round(2)

mot_cols=[c for c in df.columns if c.startswith('Q9_Motivation_')]
df['FE_MotivationCount']=df[mot_cols].sum(axis=1)
sw_cols=[c for c in df.columns if c.startswith('Q22_SwitchDriver_') and 'Nothing' not in c]
df['FE_SwitchDriverCount']=df[sw_cols].sum(axis=1)
fr_cols=[c for c in df.columns if c.startswith('Q15_Frustration_') and 'Nothing' not in c]
df['FE_FrustrationCount']=df[fr_cols].sum(axis=1)

# switching cost proxy: strong ties + fixed group + happy = hard to convert
df['FE_SwitchingCostScore']=(
    df['FE_SocialTieScore']
    + (df['Q12_GroupType']=='Fixed regular group').astype(int)*2
    + (df['Q14_Satisfaction']>=4).astype(int)*2
    - (df['Q16_ChurnIntent']>=4).astype(int)*2
).clip(lower=0)

# value perception: is RallyUp cheaper than what they pay now
df['FE_RallyUpCheaperThanCurrent']=df['Q32_PriceVsCurrent'].isin(['Much cheaper','Somewhat cheaper']).astype(int)

# ---------------------------------------------------------------
# 7. Primary modelling targets
# ---------------------------------------------------------------
df['Target_LikelyToConvert']=((df['Q35_JoinIntent']>=4) & (df['Q21_OpenToAdding']!='No')).astype(int)
def nps_cat(x): return 'Promoter' if x>=9 else ('Passive' if x>=7 else 'Detractor')
df['FE_NPS_Category']=df['Q36_NPS'].apply(nps_cat)
df['FE_IsSwitcher']=(df['Q6_CurrentSport']!='Badminton').astype(int)

# ---------------------------------------------------------------
# 8. Court assignment: 6 players per court, grouped by area + skill
#    (mimics RallyUp's skill-based queuing within a location)
# ---------------------------------------------------------------
df['_sort']=df['FE_SkillScore'].fillna(1)
df=df.sort_values(['Q2_ConvenientArea','_sort']).reset_index(drop=True)
df['Court_ID']=(df.groupby('Q2_ConvenientArea').cumcount()//6)
df['Court_Label']=df['Q2_ConvenientArea'].astype(str)+' - Court '+(df['Court_ID']+1).astype(str)
df=df.drop(columns=['_sort'])
# within-court skill spread (lower = better matched) for the grouping-accuracy analysis
court_std=df.groupby('Court_Label')['FE_SkillScore'].transform('std')
df['FE_CourtSkillSpread']=court_std.fillna(0).round(2)

# ---------------------------------------------------------------
# 9. Geo coords for the map page
# ---------------------------------------------------------------
COORDS={'Sharjah':(25.346,55.421),'Al Nahda':(25.297,55.373),'Al Qusais':(25.283,55.395),
    'Al Twar':(25.268,55.385),'Al Muteena':(25.277,55.330),'Hor Al Anz':(25.278,55.345),
    'Abu Hail':(25.286,55.338),'Deira':(25.271,55.309),'Garhoud':(25.243,55.345),
    'Rashidiya':(25.230,55.395),'Dubai Festival City':(25.221,55.353),
    'Bur Dubai':(25.263,55.297),'Al Mankhool':(25.253,55.293),
    'Oud Metha':(25.238,55.312),'Karama':(25.246,55.304)}
df['Lat']=df['Q2_ConvenientArea'].map(lambda a: COORDS.get(a,(25.27,55.33))[0])
df['Lon']=df['Q2_ConvenientArea'].map(lambda a: COORDS.get(a,(25.27,55.33))[1])
# small jitter so points don't perfectly overlap
df['Lat']=df['Lat']+rng_jit if False else df['Lat']+np.random.default_rng(1).normal(0,0.004,len(df))
df['Lon']=df['Lon']+np.random.default_rng(2).normal(0,0.004,len(df))

df.to_csv('/home/claude/rallyup_survey_clean.csv',index=False)

print("Clean shape:",df.shape)
print("\n--- Cleaning audit ---")
for k,v in audit: print(f"  {k}: {v}")
print("\n--- Target balance ---")
print(df['Target_LikelyToConvert'].value_counts(normalize=True).round(3))
print("\n--- Courts formed ---", df['Court_Label'].nunique())
print("Avg within-court skill spread:", round(df['FE_CourtSkillSpread'].mean(),3))
print("\n--- FE columns added ---")
print([c for c in df.columns if c.startswith('FE_') or c.startswith('Flag_') or c.startswith('Target_') or c.startswith('Court')])
