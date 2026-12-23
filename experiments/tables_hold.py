"""Таблицы и рисунок независимой проверки. Запуск после a2.py из каталога experiments."""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import data
out=sys.argv[1]; R=json.load(open('hold.json'))
def num(v,d=2): return f'{v:.{d}f}'.replace('.','{,}').replace('-','$-$')
def table(name,head,rows,spec):
    open(f'{out}/{name}.tex','w').write('\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n'
        %(spec,' & '.join(head),' \\\\\n'.join(' & '.join(r) for r in rows)))
names={'o_fixed':'Фиксированные пороги','cal':'Фиксированные, с учётом объёма выборок','o_adapt':'Предложенный алгоритм','soft':'Только прогнозы'}
for b in ('comp','corr'):
    table('h_'+b,['Правило','FPR, \\%','Полнота, \\%','BA, \\%'],[[t]+[num(v) for v in R[b]['rates'][m]] for m,t in names.items()],'lrrr')
def ci(b,k,s=1,d=2):
    m,l,h,_=R[b]['ci'][k]; return f'{num(s*m,d)} [{num(s*l,d)}; {num(s*h,d)}]'
table('h_ci',['Разность, п. п.','Окна состава','Повреждения входов'],
 [[t,ci('comp',k),ci('corr',k)] for k,t in [('a-f_fpr','FPR: алгоритм $-$ фиксированные'),('a-f_tpr','Полнота: алгоритм $-$ фиксированные'),
 ('a-f_ba','BA: алгоритм $-$ фиксированные'),('a-s_ba','BA: алгоритм $-$ прогнозы')]],'lcc')
C=pd.read_csv('hold_comp.csv',index_col=0)
table('h_sets',['Набор','Падения, \\%','Фиксированные','Адаптивные','Прогнозы'],
 [[n.replace('_','\\_'),num(r.deg,1)]+[f'{num(r[m+"_fpr"],1)} / {num(r[m+"_tpr"],1)}' for m in ('o_fixed','o_adapt','soft')] for n,r in C.loc[data.HOLD].iterrows()],'lrccc')
plt.rcParams.update({'font.family':'Liberation Serif','font.size':10,'pdf.fonttype':42})
o=(C.o_fixed_fpr-C.o_adapt_fpr).sort_values().index
fig,ax=plt.subplots(figsize=(6.3,5.8)); y=range(len(o))
ax.hlines(y,C.o_adapt_fpr[o],C.o_fixed_fpr[o],color='#bbbbbb',lw=1)
ax.scatter(C.o_fixed_fpr[o],y,facecolors='white',edgecolors='black',label='Фиксированные пороги')
ax.scatter(C.o_adapt_fpr[o],y,marker='s',color='#1b3a57',label='Адаптивные пороги')
ax.set_yticks(list(y),list(o)); ax.set_xlabel('Доля ложных срабатываний, %')
ax.legend(loc='lower center',bbox_to_anchor=(.4,1),ncol=2,frameon=False); ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{out}/fpr_hold.pdf',metadata={'CreationDate':None})
