"""
RallyUp synthetic survey dataset generator (500 respondents).
Mirrors the 38-question conversion survey. Persona-driven correlations,
realistic noise + outliers, then a feature-engineering pass that adds clean,
clearly-named derived columns for the dashboard.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(2025)
N = 500

# Sharjah -> Karama corridor
AREAS = ['Sharjah','Al Nahda','Al Qusais','Al Twar','Al Muteena','Hor Al Anz',
         'Abu Hail','Deira','Garhoud','Rashidiya','Dubai Festival City',
         'Bur Dubai','Al Mankhool','Oud Metha','Karama']
AREA_P = np.array([0.16,0.13,0.10,0.05,0.04,0.05,0.05,0.11,0.05,0.04,0.04,0.07,0.04,0.03,0.04])
AREA_P = AREA_P/AREA_P.sum()

# Approx coordinates (lat, lon) for geographic analysis
AREA_COORDS = {
    'Sharjah':(25.346,55.421),'Al Nahda':(25.297,55.373),'Al Qusais':(25.283,55.395),
    'Al Twar':(25.268,55.385),'Al Muteena':(25.277,55.330),'Hor Al Anz':(25.278,55.345),
    'Abu Hail':(25.286,55.338),'Deira':(25.271,55.309),'Garhoud':(25.243,55.345),
    'Rashidiya':(25.230,55.395),'Dubai Festival City':(25.221,55.353),
    'Bur Dubai':(25.263,55.297),'Al Mankhool':(25.253,55.293),
    'Oud Metha':(25.238,55.312),'Karama':(25.246,55.304),
}

SPORTS = ['Badminton','Padel','Tennis','Squash','Table tennis','Other']
# Personas drive correlated answers
PERSONAS = ['Competitive Converter','Social Player','Casual Curious',
            'Badminton Loyalist','Budget Student','Reluctant/Low-intent']
PERSONA_P = [0.18,0.22,0.20,0.15,0.13,0.12]
persona = rng.choice(PERSONAS, size=N, p=PERSONA_P)

def pick(opts, p, size=None):
    p = np.array(p, dtype=float); p = p/p.sum()
    return rng.choice(opts, size=size, p=p)

def likert(mean, sd=1.0):
    return int(np.clip(round(rng.normal(mean, sd)), 1, 5))

rows = []
for i in range(N):
    seg = persona[i]
    rid = f"RU{1001+i}"

    # ---- Section A ----
    q1 = 'Yes'
    area = pick(AREAS, AREA_P)
    q2_area = str(area)

    if seg == 'Budget Student':
        age = int(np.clip(rng.normal(22,3),16,60))
    elif seg == 'Badminton Loyalist':
        age = int(np.clip(rng.normal(34,8),18,65))
    else:
        age = int(np.clip(rng.normal(31,8),16,68))

    gender = pick(['Male','Female','Prefer not to say'], [0.6,0.37,0.03])
    if seg == 'Budget Student':
        emp = pick(['Full-time','Part-time','Student','Freelance','Not working'],[0.08,0.12,0.7,0.08,0.02])
    else:
        emp = pick(['Full-time','Part-time','Student','Freelance','Not working'],[0.62,0.1,0.1,0.13,0.05])

    # ---- Section B: current sport ----
    if seg == 'Badminton Loyalist':
        sport = pick(SPORTS,[0.85,0.04,0.03,0.02,0.04,0.02])
    elif seg == 'Competitive Converter':
        sport = pick(SPORTS,[0.15,0.4,0.22,0.13,0.05,0.05])
    elif seg == 'Social Player':
        sport = pick(SPORTS,[0.3,0.3,0.15,0.08,0.12,0.05])
    else:
        sport = pick(SPORTS,[0.35,0.25,0.15,0.1,0.1,0.05])
    sport = str(sport)

    tenure = pick(['Under 3 months','3-12 months','1-3 years','3+ years'],
                  [0.12,0.25,0.35,0.28] if seg!='Casual Curious' else [0.3,0.35,0.25,0.1])

    if seg == 'Badminton Loyalist':
        freq = pick(['Daily','4-6x/week','2-3x/week','Once a week','A few times a month','Rarely'],
                    [0.12,0.22,0.4,0.15,0.08,0.03])
    elif seg == 'Reluctant/Low-intent':
        freq = pick(['Daily','4-6x/week','2-3x/week','Once a week','A few times a month','Rarely'],
                    [0.01,0.03,0.12,0.24,0.35,0.25])
    else:
        freq = pick(['Daily','4-6x/week','2-3x/week','Once a week','A few times a month','Rarely'],
                    [0.05,0.12,0.35,0.25,0.15,0.08])

    # motivations multi-select (Q9)
    mot_opts = ['Fitness','Socialising','Competition','StressRelief','Skill','Routine','FamilyFriends']
    base_mot = {'Fitness':0.55,'Socialising':0.4,'Competition':0.3,'StressRelief':0.45,
                'Skill':0.35,'Routine':0.3,'FamilyFriends':0.25}
    if seg=='Competitive Converter': base_mot['Competition']=0.85; base_mot['Skill']=0.6
    if seg=='Social Player': base_mot['Socialising']=0.85; base_mot['FamilyFriends']=0.5
    if seg=='Casual Curious': base_mot['Fitness']=0.65; base_mot['StressRelief']=0.6
    mot = {f'Q9_Motivation_{k}': int(rng.random()<v) for k,v in base_mot.items()}

    # spend split (Q10 per session, Q11 monthly other)
    if sport in ('Padel','Tennis'):
        spend_session = max(0, rng.normal(70,25))
    elif sport=='Squash':
        spend_session = max(0, rng.normal(45,15))
    elif sport=='Badminton':
        spend_session = max(0, rng.normal(35,15))
    else:
        spend_session = max(0, rng.normal(30,15))
    if seg=='Budget Student': spend_session *= 0.6
    spend_session = round(spend_session,0)
    spend_month_other = round(max(0, rng.normal(250,180)),0)

    group_type = pick(['Fixed regular group','Mostly ad hoc','Mix of both'],[0.4,0.3,0.3])
    social_ties = pick(['Very strong','Somewhat','Weak','Play alone'],
                       [0.35,0.35,0.2,0.1] if seg=='Social Player' else [0.2,0.4,0.25,0.15])

    if seg=='Reluctant/Low-intent':
        satisfaction = likert(4.2,0.8)   # happy where they are -> low intent to move
    elif seg in ('Competitive Converter','Casual Curious'):
        satisfaction = likert(2.8,1.0)   # unmet needs
    else:
        satisfaction = likert(3.4,1.0)

    # frustrations multi-select (Q15)
    fr_opts = ['NoShows','Cost','SkillMismatch','VenueQuality','Distance',
               'NoCompetitiveStructure','NoCoaching','Scheduling','NothingItsGreat']
    fr = {f'Q15_Frustration_{k}':0 for k in fr_opts}
    if satisfaction>=4 and rng.random()<0.6:
        fr['Q15_Frustration_NothingItsGreat']=1
    else:
        pool = ['NoShows','Cost','SkillMismatch','VenueQuality','Distance','NoCompetitiveStructure','NoCoaching','Scheduling']
        if seg=='Competitive Converter': weights=[0.5,0.2,0.55,0.2,0.2,0.6,0.35,0.3]
        elif seg=='Budget Student': weights=[0.35,0.7,0.3,0.2,0.3,0.2,0.25,0.35]
        elif seg=='Casual Curious': weights=[0.55,0.3,0.4,0.25,0.3,0.25,0.4,0.4]
        else: weights=[0.45,0.35,0.35,0.25,0.3,0.3,0.3,0.35]
        for k,w in zip(pool,weights):
            fr[f'Q15_Frustration_{k}']=int(rng.random()<w)

    churn_intent = likert(2.2,1.0) if seg=='Reluctant/Low-intent' else likert(3.0,1.1)

    # ---- Section C: switchers ----
    is_badminton = sport=='Badminton'
    if is_badminton:
        skill_transfer = np.nan
        played_before = 'Yes'
    else:
        skill_transfer = likert(3.6,1.0) if sport in ('Tennis','Squash','Padel') else likert(2.8,1.1)
        played_before = str(pick(['Yes','No'],[0.6,0.4]))

    if is_badminton:
        cost_vs = 'About the same'; access_vs='About the same'
    else:
        # badminton positioned as cheaper + more accessible (true to the pitch, but with noise)
        cost_vs = str(pick(['Much cheaper','Somewhat cheaper','About the same','More expensive','Not sure'],
                           [0.3,0.35,0.18,0.05,0.12]))
        access_vs = str(pick(['Much more accessible','Somewhat more','About the same','Less accessible','Not sure'],
                             [0.28,0.34,0.2,0.06,0.12]))

    if seg=='Reluctant/Low-intent':
        add_along = pick(['Yes','Maybe','No'],[0.2,0.4,0.4])
    elif seg in ('Competitive Converter','Casual Curious','Social Player'):
        add_along = pick(['Yes','Maybe','No'],[0.6,0.32,0.08])
    else:
        add_along = pick(['Yes','Maybe','No'],[0.5,0.4,0.1])

    # switch drivers multi-select (Q22)
    sw_opts = ['LowerCost','CloserCourts','SkillMatch','FriendsPlaying','EasyBooking',
               'Coaching','ReliableTurnout','FreeFirstSession','NothingWouldSwitch']
    sw = {f'Q22_SwitchDriver_{k}':0 for k in sw_opts}
    if add_along=='No' and rng.random()<0.5:
        sw['Q22_SwitchDriver_NothingWouldSwitch']=1
    else:
        pool=['LowerCost','CloserCourts','SkillMatch','FriendsPlaying','EasyBooking','Coaching','ReliableTurnout','FreeFirstSession']
        if seg=='Budget Student': weights=[0.75,0.45,0.4,0.5,0.45,0.4,0.4,0.7]
        elif seg=='Competitive Converter': weights=[0.4,0.4,0.75,0.35,0.4,0.55,0.65,0.4]
        elif seg=='Social Player': weights=[0.45,0.45,0.4,0.75,0.45,0.35,0.5,0.5]
        else: weights=[0.55,0.45,0.45,0.45,0.45,0.4,0.5,0.55]
        for k,w in zip(pool,weights):
            sw[f'Q22_SwitchDriver_{k}']=int(rng.random()<w)

    # ---- Section D ----
    if is_badminton:
        std_map={'Badminton Loyalist':[0.02,0.15,0.5,0.33]}
        skill = pick(['Never/just starting','Casual','Intermediate','Advanced'],
                     std_map.get(seg,[0.05,0.3,0.45,0.2]))
    else:
        skill = pick(['Never/just starting','Casual','Intermediate','Advanced'],
                     [0.45,0.35,0.15,0.05] if played_before=='No' else [0.15,0.45,0.3,0.1])
    skill=str(skill)

    existing_option = pick(['Yes happy','Yes but would consider better','No dont have one'],
                           [0.5,0.35,0.15] if seg=='Badminton Loyalist' else [0.12,0.4,0.48])

    concept_appeal = ({'Competitive Converter':4.3,'Social Player':4.1,'Casual Curious':3.8,
                       'Badminton Loyalist':4.0,'Budget Student':3.9,'Reluctant/Low-intent':2.4}[seg])
    concept_appeal = likert(concept_appeal,0.8)

    # ---- Section E scheduling ----
    cur_days = {f'Q24_CurrentDay_{d}':int(rng.random()<0.35) for d in ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']}
    cur_time = pick(['Morning','Evening','Both'],[0.3,0.5,0.2])
    new_slots = {f'Q25_NewSlot_{s}':int(rng.random()< (0.45 if s!='Evening' else 0.5))
                 for s in ['7-9AM','8-10AM','9-11AM','Evening']}
    if sum(new_slots.values())==0: new_slots['Q25_NewSlot_8-10AM']=1

    # session format multi-select (Q26)
    fmt_opts=['CasualSocial','SkillMatchedCompetitive','MixedDoubles','GenderSpecific',
              'CoachingDrills','BeginnerFriendly','OpenDropIn']
    fmt_base={'CasualSocial':0.5,'SkillMatchedCompetitive':0.45,'MixedDoubles':0.35,
              'GenderSpecific':0.15,'CoachingDrills':0.3,'BeginnerFriendly':0.3,'OpenDropIn':0.4}
    if seg=='Competitive Converter': fmt_base['SkillMatchedCompetitive']=0.8
    if seg=='Social Player': fmt_base['CasualSocial']=0.8; fmt_base['MixedDoubles']=0.55
    if seg=='Casual Curious': fmt_base['BeginnerFriendly']=0.6; fmt_base['CasualSocial']=0.6
    fmt={f'Q26_Format_{k}':int(rng.random()<v) for k,v in fmt_base.items()}

    # ---- Section F incentives ----
    comp_games = likert({'Competitive Converter':4.5,'Social Player':3.2,'Casual Curious':3.0,
                         'Badminton Loyalist':4.0,'Budget Student':3.4,'Reluctant/Low-intent':2.5}[seg],0.8)
    coaching = likert({'Competitive Converter':3.8,'Social Player':3.2,'Casual Curious':4.0,
                       'Badminton Loyalist':3.2,'Budget Student':3.9,'Reluctant/Low-intent':2.6}[seg],0.9)
    tourn = likert({'Competitive Converter':4.2,'Social Player':3.3,'Casual Curious':3.1,
                    'Badminton Loyalist':3.7,'Budget Student':3.5,'Reluctant/Low-intent':2.4}[seg],0.9)
    tourn_role = pick(['Nice occasional extra','One of several reasons','A main reason','Not important'],
                      [0.4,0.3,0.15,0.15] if seg!='Competitive Converter' else [0.3,0.35,0.25,0.1])
    top_incentive = str(pick(['Competitive ranked games','Coaching','Occasional tournaments',
                              'Better organization/reliability','Lower cost','None particularly'],
                             {'Competitive Converter':[0.4,0.1,0.15,0.2,0.1,0.05],
                              'Social Player':[0.1,0.1,0.1,0.4,0.2,0.1],
                              'Casual Curious':[0.1,0.3,0.1,0.25,0.2,0.05],
                              'Badminton Loyalist':[0.2,0.1,0.15,0.4,0.1,0.05],
                              'Budget Student':[0.1,0.15,0.1,0.15,0.45,0.05],
                              'Reluctant/Low-intent':[0.1,0.1,0.1,0.2,0.2,0.3]}[seg]))

    # ---- Section G pricing (fixed 25/15) ----
    price_rating = ({'Budget Student':3.4,'Competitive Converter':4.0,'Social Player':3.9,
                     'Casual Curious':3.8,'Badminton Loyalist':4.0,'Reluctant/Low-intent':3.0}[seg])
    # cheaper current spenders rate value higher
    if spend_session>60: price_rating+=0.4
    price_rating = likert(price_rating,0.8)
    price_vs_current = str(pick(['Much cheaper','Somewhat cheaper','About the same','More expensive','Not sure'],
                                [0.35,0.3,0.2,0.05,0.1] if spend_session>40 else [0.15,0.25,0.35,0.15,0.1]))
    pay_pref = str(pick(['Pay-per-session','Monthly package','No preference'],
                        [0.5,0.3,0.2] if seg!='Badminton Loyalist' else [0.35,0.45,0.2]))
    commit_sessions = pick(['0','1','2','3+'],
                           {'Competitive Converter':[0.03,0.2,0.4,0.37],
                            'Social Player':[0.05,0.35,0.4,0.2],
                            'Casual Curious':[0.1,0.45,0.35,0.1],
                            'Badminton Loyalist':[0.02,0.18,0.4,0.4],
                            'Budget Student':[0.08,0.4,0.35,0.17],
                            'Reluctant/Low-intent':[0.45,0.4,0.12,0.03]}[seg])

    # ---- Section H overall ----
    join_intent = ({'Competitive Converter':4.4,'Social Player':4.1,'Casual Curious':3.7,
                    'Badminton Loyalist':4.0,'Budget Student':3.8,'Reluctant/Low-intent':2.2}[seg])
    join_intent = int(np.clip(round(rng.normal(join_intent,0.7)),1,5))
    nps = int(np.clip(round((join_intent-1)*2.3 + rng.normal(0,1.4)),0,10))
    attention = 'Neutral'  # correct answer; noise added later

    behavioral = pick([
        'If sessions are consistent and start on time',
        'If the players are around my level',
        'If it fits my work schedule',
        'If friends join too',
        'If the price stays low',
        'If courts are close to home',
        'Need to try one session first',
        ''], [0.18,0.16,0.14,0.12,0.1,0.1,0.12,0.08])

    row = {
        'RespondentID':rid,'Persona_GroundTruth':seg,
        'Q1_InCorridor':q1,'Q2_ConvenientArea':q2_area,'Q3_Age':age,'Q4_Gender':str(gender),
        'Q5_Employment':str(emp),'Q6_CurrentSport':sport,'Q7_Tenure':str(tenure),'Q8_Frequency':str(freq),
        **mot,
        'Q10_SpendPerSession_AED':spend_session,'Q11_SpendMonthlyOther_AED':spend_month_other,
        'Q12_GroupType':str(group_type),'Q13_SocialTies':str(social_ties),'Q14_Satisfaction':satisfaction,
        **fr,
        'Q16_ChurnIntent':churn_intent,
        'Q17_SkillTransfer':skill_transfer,'Q18_PlayedBadmintonBefore':played_before,
        'Q19_BadmintonCostVsCurrent':cost_vs,'Q20_BadmintonAccessVsCurrent':access_vs,
        'Q21_OpenToAdding':str(add_along),
        **sw,
        'Q23_BadmintonSkill':skill,'Q24_ExistingOption':str(existing_option),'Q25_ConceptAppeal':concept_appeal,
        **cur_days,'Q24_CurrentTime':str(cur_time),
        **new_slots,
        **fmt,
        'Q26_CompGamesAppeal':comp_games,'Q27_CoachingAppeal':coaching,'Q28_TournamentAppeal':tourn,
        'Q29_TournamentRole':str(tourn_role),'Q30_TopIncentive':top_incentive,
        'Q31_PriceRating':price_rating,'Q32_PriceVsCurrent':price_vs_current,'Q33_PayPreference':pay_pref,
        'Q34_CommitSessionsPerWeek':str(commit_sessions),
        'Q35_JoinIntent':join_intent,'Q36_NPS':nps,'Q37_AttentionCheck':attention,'Q38_Behavioral':str(behavioral),
    }
    rows.append(row)

df = pd.DataFrame(rows)

# =========================================================================
# INJECT NOISE + OUTLIERS (realistic dirty data)
# =========================================================================
# 1. Missing values on optional-feeling numeric fields
for col,frac in [('Q10_SpendPerSession_AED',0.04),('Q11_SpendMonthlyOther_AED',0.05),('Q3_Age',0.02)]:
    m = rng.random(N)<frac
    df.loc[m,col]=np.nan

# 2. Attention-check failures (~6%) -> wrong answer
fail = rng.random(N)<0.06
df.loc[fail,'Q37_AttentionCheck']=rng.choice(['Agree','Disagree','Strongly agree'],size=fail.sum())

# 3. Spend outliers (data entry / genuine big spenders)
out_idx = rng.choice(N,8,replace=False)
df.loc[out_idx,'Q10_SpendPerSession_AED']=rng.integers(200,600,8)

# 4. Age outliers/typos
age_out = rng.choice(N,4,replace=False)
df.loc[age_out,'Q3_Age']=rng.choice([1,2,120,150],4)

# 5. Contradictory rows (low appeal but high intent) - careless responders
contra = rng.choice(N,7,replace=False)
df.loc[contra,'Q25_ConceptAppeal']=1
df.loc[contra,'Q35_JoinIntent']=5

# 6. A few duplicated near-rows
dups = df.loc[rng.choice(N,4,replace=False)].copy()
dups['RespondentID']=[f'RU9{i:03d}' for i in range(4)]
df = pd.concat([df,dups],ignore_index=True)
df = df.sample(frac=1,random_state=7).reset_index(drop=True)

df.to_csv('/home/claude/rallyup_survey_raw.csv',index=False)
print("Raw shape:",df.shape)
print(df['Persona_GroundTruth'].value_counts())
