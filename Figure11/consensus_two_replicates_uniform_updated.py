#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

OUTPUT_DIR = 'consensus_sensitivity_results_updated'
os.makedirs(OUTPUT_DIR, exist_ok=True)
rcParams.update({'axes.unicode_minus':False,'font.sans-serif':['Arial','DejaVu Sans'],'font.size':10,'axes.titlesize':12,'axes.labelsize':11,'figure.dpi':300,'savefig.bbox':'tight'})
rcParams['svg.fonttype'] = 'none'
COLOR_LIST = list(plt.get_cmap('tab20').colors)
def save_table(df, name, index=False):
    df.to_csv(os.path.join(OUTPUT_DIR,name+'.csv'),index=index,encoding='utf-8-sig')
def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR,name+'.png'),dpi=300)
    plt.savefig(os.path.join(OUTPUT_DIR,name+'.svg'),format='svg')
    plt.close()

df = pd.read_csv('gbsa(2).csv')
df.columns = df.columns.str.strip()
required = ['Compound','GBSA1','GBSA1Std','GBSA2','GBSA2Std','CNN_pose1','CNN_affinity1','CNN_affinity2','CNN_pose2']
if set(required)-set(df): raise ValueError(f'Missing columns: {set(required)-set(df)}')
for c in required[1:]: df[c] = pd.to_numeric(df[c],errors='raise')
if df[required].isna().any().any() or not np.isfinite(df[required[1:]].to_numpy()).all(): raise ValueError('Missing or non-finite data')
if df.Compound.duplicated().any(): raise ValueError('Duplicate Compound IDs')
# Correct swapped headers in the supplied file, only if the ranges support it.
if df.CNN_affinity2.between(0,1).all() and (df.CNN_pose2>1).all():
    df = df.rename(columns={'CNN_affinity2':'CNN_pose2','CNN_pose2':'CNN_affinity2'})
for c in ['CNN_pose1','CNN_pose2']:
    if not df[c].between(0,1).all(): raise ValueError(f'Invalid pose scores: {c}')
df['GBSA'] = df[['GBSA1','GBSA2']].mean(axis=1)
df['GBSA_SD'] = df[['GBSA1','GBSA2']].std(axis=1,ddof=1)
for c in ['CNN_affinity','CNN_pose']:
    df[c] = df[[c+'1',c+'2']].mean(axis=1)
    df[c+'_SD'] = df[[c+'1',c+'2']].std(axis=1,ddof=1)
for i in [1,2]: df[f'GninaScore_{i}'] = df[f'CNN_affinity{i}']*df[f'CNN_pose{i}']
df['GninaScore'] = df[['GninaScore_1','GninaScore_2']].mean(axis=1)
df['GninaScore_SD'] = df[['GninaScore_1','GninaScore_2']].std(axis=1,ddof=1)
df['GBSA_positive'] = -df.GBSA

def norm(s, lo=None, hi=None, floor=0):
    lo = s.min() if lo is None else lo
    hi = s.max() if hi is None else hi
    return pd.Series(1.,index=s.index) if hi==lo else floor+(1-floor)*(s-lo)/(hi-lo)
def rank(s): return s.rank(method='min',ascending=False).astype(int)
df['Norm_GBSA'] = norm(df.GBSA_positive)
df['Norm_Gnina'] = norm(df.GninaScore)
weights = {'0.5_0.5':(.5,.5),'0.7_0.3':(.7,.3),'0.3_0.7':(.3,.7)}
for name,(g,c) in weights.items():
    df['Score_'+name] = df.Norm_GBSA**g * df.Norm_Gnina**c
    df['Rank_'+name] = rank(df['Score_'+name])
df['FinalScore'] = df['Score_0.7_0.3']; df['Rank'] = df['Rank_0.7_0.3']
# Optional boundary sensitivity: nonzero normalization floor.
df['Score_floor_0.01'] = norm(df.GBSA_positive,floor=.01)**.7 * norm(df.GninaScore,floor=.01)**.3
df['Rank_floor_0.01'] = rank(df['Score_floor_0.01'])
# Replicate comparison uses shared bounds across both replicates and their mean.
gvals = -df[['GBSA1','GBSA2']].to_numpy(); cvals = df[['GninaScore_1','GninaScore_2']].to_numpy()
for i in [1,2]:
    df[f'ReplicateScore_{i}'] = norm(-df[f'GBSA{i}'],gvals.min(),gvals.max())**.7 * norm(df[f'GninaScore_{i}'],cvals.min(),cvals.max())**.3
    df[f'ReplicateRank_{i}'] = rank(df[f'ReplicateScore_{i}'])
df['SharedScaleMeanScore'] = norm(df.GBSA_positive,gvals.min(),gvals.max())**.7 * norm(df.GninaScore,cvals.min(),cvals.max())**.3
df['SharedScaleMeanRank'] = rank(df.SharedScaleMeanScore)
df['ReplicateRankShift'] = (df.ReplicateRank_1-df.ReplicateRank_2).abs()
d = df.sort_values('FinalScore',ascending=False).reset_index(drop=True)
save_table(d,'final_consensus_scores')
rank_cols = ['Rank_'+k for k in weights]
s = d[['Compound','Norm_GBSA','Norm_Gnina']+[c for k in weights for c in ['Score_'+k,'Rank_'+k]]].copy()
for k in ['0.5_0.5','0.3_0.7']: s['DeltaRank_'+k] = s['Rank_'+k]-s['Rank_0.7_0.3']
s['MaxRankShift'] = s[['DeltaRank_0.5_0.5','DeltaRank_0.3_0.7']].abs().max(axis=1)
save_table(s,'sensitivity_analysis_ranking')
corr = d[rank_cols].corr(method='spearman'); save_table(corr,'sensitivity_spearman_correlation',True)
repcols=['ReplicateRank_1','ReplicateRank_2','SharedScaleMeanRank']
save_table(d[['Compound','GBSA1','GBSA2','GBSA_SD','GninaScore_1','GninaScore_2','GninaScore_SD']+repcols+['ReplicateRankShift','Rank','Rank_floor_0.01']],'replicate_stability')
repcorr=d[repcols].corr(method='spearman'); save_table(repcorr,'replicate_spearman_correlation',True)
rows=[]
for n in [3,5,10,20]:
    if len(d)<n: continue
    sets=[set(d.loc[d[c]<=n,'Compound']) for c in rank_cols]; common=set.intersection(*sets); union=set.union(*sets)
    rows.append(dict(TopN=n,Common_All_Three=len(common),Common_Fraction=len(common)/n,Jaccard_All=len(common)/len(union),Common_Compounds='; '.join(sorted(common)),Actual_Set_Sizes='; '.join(map(str,map(len,sets)))))
top=pd.DataFrame(rows); save_table(top,'sensitivity_topN_stability')
rows=[]
for n in [3,5,10]:
    if len(d)<n: continue
    a,b=[set(d.loc[d[c]<=n,'Compound']) for c in repcols[:2]]
    rows.append(dict(TopN=n,Common=len(a&b),Jaccard=len(a&b)/len(a|b),Common_Compounds='; '.join(sorted(a&b))))
save_table(pd.DataFrame(rows),'replicate_topN_stability')
mean_rho=corr.to_numpy()[np.triu_indices(3,1)].mean()
summary=pd.DataFrame({'Metric':['Mean pairwise Spearman rho','Median maximum rank shift','Largest observed rank shift','Replicate Spearman rho','Normalization floor Spearman rho'],'Value':[mean_rho,s.MaxRankShift.median(),s.MaxRankShift.max(),repcorr.iloc[0,1],d.Rank.corr(d['Rank_floor_0.01'],method='spearman')]}); save_table(summary,'sensitivity_summary')
colors=[COLOR_LIST[i%len(COLOR_LIST)] for i in range(len(d))]; x=np.arange(len(d)); ids=d.Compound
# Unified geometry for the three vertical bar charts.
FIG_SIZE = (10, 6)
BAR_WIDTH = 0.6
BAR_ALPHA = 1.0

def unified_bar_axes():
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    fig.subplots_adjust(left=0.10, right=0.88, bottom=0.20, top=0.92)
    ax.set_xlim(-0.5, len(x)-0.5)
    ax.set_xticks(x, ids, rotation=45)
    ax.set_xlabel('Compound ID')
    ax.set_axisbelow(True)
    ax.grid(axis='y', linestyle='--', color='gray', alpha=.5, linewidth=.8)
    return fig, ax

def save_unified(fig, name):
    # Override global tight cropping to preserve identical canvas dimensions.
    with plt.rc_context({'savefig.bbox': None}):
        fig.savefig(os.path.join(OUTPUT_DIR, name+'.png'), dpi=300)
        fig.savefig(os.path.join(OUTPUT_DIR, name+'.svg'), format='svg')
    plt.close(fig)

fig, ax = unified_bar_axes()
bars = ax.bar(x, d.FinalScore, color=colors, width=BAR_WIDTH, alpha=BAR_ALPHA, zorder=3)
ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
ax.set_ylim(0, max(.1, d.FinalScore.max()*1.15))
ax.set_ylabel('Final Consensus Score')
ax.set_title('MM/GBSA + Gnina Consensus Score Ranking')
save_unified(fig, '1_consensus_score_ranking')

for show_error, name in [(True, '2_gbsa_gnina_comparison'), (False, '2_gbsa_gnina_comparison_no_error')]:
    fig, ax = unified_bar_axes()
    suffix = 'mean ± SD' if show_error else 'mean'
    ax.bar(x, d.GBSA_positive, color=colors, width=BAR_WIDTH, alpha=BAR_ALPHA,
           zorder=3, label=f'-GBSA ({suffix})',
           **({'yerr': d.GBSA_SD, 'capsize': 3} if show_error else {}))
    ax.set_ylabel('-GBSA (kcal/mol)')
    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.patch.set_visible(False)
    if show_error:
        ax2.errorbar(x, d.GninaScore, yerr=d.GninaScore_SD, fmt='o-', color='black', capsize=3, label=f'GninaScore ({suffix})')
    else:
        ax2.plot(x, d.GninaScore, 'o-', color='black', label=f'GninaScore ({suffix})')
    ax2.set_ylabel('GninaScore')
    h,l = ax.get_legend_handles_labels()
    h2,l2 = ax2.get_legend_handles_labels()
    ax2.legend(h+h2,l+l2,loc='upper right')
    ax.set_title('GBSA vs GninaScore Comparison')
    save_unified(fig, name)
plt.figure(figsize=(8,8)); sc=plt.scatter(d.Norm_GBSA,d.Norm_Gnina,c=d.FinalScore,cmap='viridis',s=100,edgecolors='k');
for _,r in d.iterrows(): plt.annotate(r.Compound,(r.Norm_GBSA,r.Norm_Gnina),xytext=(4,4),textcoords='offset points',fontsize=8)
plt.xlim(-.05,1.1); plt.ylim(-.05,1.1); plt.xlabel('Normalized GBSA Score'); plt.ylabel('Normalized Gnina Score'); plt.colorbar(sc,label='Final Consensus Score'); save_fig('3_normalized_score_scatter')
plt.figure(figsize=(10,6)); bars=plt.barh(ids.iloc[::-1],d.FinalScore.iloc[::-1],color=colors[::-1]); plt.bar_label(bars,fmt='%.3f',padding=3); plt.xlim(0,max(.1,d.FinalScore.max()*1.15)); plt.xlabel('Final Consensus Score'); save_fig('4_horizontal_score_ranking')
plt.figure(figsize=(10,7));
for i,r in s.iterrows(): plt.plot([0,1,2],r[rank_cols].astype(float),marker='o',color=colors[i],label=r.Compound)
plt.xticks([0,1,2],['0.5 / 0.5','0.7 / 0.3','0.3 / 0.7']); plt.gca().invert_yaxis(); plt.ylabel('Compound Rank'); plt.xlabel('GBSA / Gnina Weight'); plt.legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8); save_fig('5_ranking_sensitivity')
def heatmap(corr,labels,name):
    fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(corr,vmin=0 if corr.to_numpy().min() >= 0 else -1,vmax=1,cmap='viridis'); ax.set_xticks(range(len(labels)),labels); ax.set_yticks(range(len(labels)),labels)
    ax.set_title('Spearman Rank Correlation',fontweight='bold')
    axis_label = 'Weight Scheme' if name.startswith('6_') else 'Calculation Scheme'
    ax.set_xlabel(axis_label,fontweight='bold'); ax.set_ylabel(axis_label,fontweight='bold')
    for i in range(len(labels)):
        for j in range(len(labels)): ax.text(j,i,f'{corr.iloc[i,j]:.3f}',ha='center',va='center')
    fig.colorbar(im,ax=ax,label='Spearman ρ'); save_fig(name)
heatmap(corr,['0.5 / 0.5','0.7 / 0.3','0.3 / 0.7'],'6_spearman_rank_correlation')
r=s.sort_values('MaxRankShift'); plt.figure(figsize=(9,7)); plt.barh(r.Compound,r.MaxRankShift); plt.xlabel('Maximum Absolute Rank Shift'); save_fig('7_maximum_rank_shift')
for cols,mean,sd,ylabel,name in [(['GBSA1','GBSA2'],'GBSA','GBSA_SD','MM/GBSA (kcal/mol)','8_gbsa_replicates'),(['GninaScore_1','GninaScore_2'],'GninaScore','GninaScore_SD','GninaScore','9_gnina_replicates')]:
    plt.figure(figsize=(11,6)); plt.errorbar(x,d[mean],yerr=d[sd],fmt='o',color='black',capsize=4,label='Mean ± replicate SD'); plt.scatter(x-.12,d[cols[0]],label='Replicate 1'); plt.scatter(x+.12,d[cols[1]],label='Replicate 2'); plt.xticks(x,ids,rotation=45); plt.ylabel(ylabel); plt.legend(); save_fig(name)
heatmap(repcorr,['Replicate 1','Replicate 2','Mean (shared scale)'],'10_replicate_rank_correlation')
print('Calculation completed successfully!'); print(d[['Compound','GBSA','GBSA_SD','GninaScore','FinalScore','Rank']].to_string(index=False)); print(summary.to_string(index=False)); print(top.to_string(index=False)); print(os.path.abspath(OUTPUT_DIR))
