import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':9})
p = pd.read_csv('../results/eval/paired_unseen.csv')
order = [('rag','RAG (population + personal)'),('rag_pop','RAG, population only'),('rag_text','RAG + language-model context'),
         ('rag_struct','RAG + same context, one-hot'),('base_text','Backbone + language-model context'),('base_long','3-h input'),
         ('rag_long','RAG + 3-h input'),('rag_tod','RAG, routine-aware retrieval'),('rag_long_tod','RAG, 3-h + routine-aware'),
         ('err_corr','Personal error retrieval'),('ensemble','Ensemble (chosen on dev.)')]
fig, axes = plt.subplots(1, 4, figsize=(10, 4.2), sharey=True)
for ax, (h, met, title) in zip(axes, [(30,'rmse','30 min, all readings'),(30,'rmse_low','30 min, readings <70'),(60,'rmse','60 min, all readings'),(60,'rmse_low','60 min, readings <70')]):
    for i,(v,lab) in enumerate(order):
        r = p[(p.ref=='base')&(p.new==v)&(p.metric==met)&(p.h==h)].iloc[0]
        c = '#2A78D6' if r.ci_hi < 0 else ('#D85A30' if r.ci_lo > 0 else '#888780')
        ax.plot([r.ci_lo, r.ci_hi],[i,i],color=c,lw=1.6); ax.plot(r.mean_diff,i,'o',color=c,ms=4)
    ax.axvline(0,color='#444441',lw=0.6); ax.set_title(title,fontsize=9); ax.set_xlabel('Δ RMSE vs backbone (mg/dL)')
    ax.grid(axis='x',color='#D3D1C7',lw=0.4)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([l for _,l in order]); axes[0].invert_yaxis()
fig.text(0.99,0.01,'blue: better than backbone   orange: worse   grey: no clear difference (95% bootstrap CI, 157 unseen patients)',ha='right',fontsize=8,color='#52514E')
plt.tight_layout(rect=(0,0.03,1,1)); plt.savefig('../figures/fig_forest_unseen.png',dpi=200); plt.savefig('../figures/fig_forest_unseen.pdf')
