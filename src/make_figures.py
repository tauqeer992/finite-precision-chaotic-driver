import csv, collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
U='/home/hatch/workspace/user/files/'
O='/home/hatch/workspace/third-paper-finite-precision/manuscript/figures/'
rows=list(csv.DictReader(open(U+'factorial_summary.csv')))
# Fig1 entropy by config grouped extractor
labels=[r['config'].replace('/none','') for r in rows]
fig,ax=plt.subplots(figsize=(10,4.2))
ax.bar(range(len(rows)),[float(r['ks_entropy_med']) for r in rows])
ax.set_xticks(range(len(rows))); ax.set_xticklabels(labels,rotation=55,ha='right',fontsize=7)
ax.set_ylabel('Keystream entropy\n(bits/byte, median)'); ax.set_ylim(0,8.4); ax.grid(axis='y',alpha=.3)
fig.tight_layout(); fig.savefig(O+'fig1_factorial_entropy.pdf',bbox_inches='tight'); plt.close(fig)
# Fig2 keysens merged
rows=list(csv.DictReader(open(U+'keysens_summary.csv')))
by=collections.defaultdict(list)
for r in rows: by[r['config']].append(r)
fig,ax=plt.subplots(figsize=(7,4.2))
for k,v in by.items():
 v=sorted(v,key=lambda r:int(r['pert_lsb']))
 ax.plot([int(r['pert_lsb']) for r in v],[int(r['merged'].split('/')[0]) for r in v],marker='o',label=k)
ax.set_xscale('log',base=2); ax.set_xlabel('Perturbation (LSB/ULP)'); ax.set_ylabel('Merged keys /30'); ax.legend(fontsize=7); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(O+'fig2_keysens.pdf'); plt.close(fig)
# Fig3 masking: driver entropy vs cipher entropy ranges
rob=list(csv.DictReader(open(U+'robustness_summary.csv')))
cfgs=sorted(set(r['config'] for r in rob))
fig,ax=plt.subplots(figsize=(8,4.2))
for i,c in enumerate(cfgs):
 vals=[float(r['diff_npcr_med']) for r in rob if r['config']==c]
 ax.plot([i]*len(vals),vals,'o')
ax.axhline(99.6094,color='r',ls='--',label='Ideal NPCR')
ax.set_xticks(range(len(cfgs))); ax.set_xticklabels(cfgs,rotation=45,ha='right',fontsize=7)
ax.set_ylabel('Differential NPCR (%)'); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(O+'fig3_masking_npcr.pdf'); plt.close(fig)
print('figures done')
