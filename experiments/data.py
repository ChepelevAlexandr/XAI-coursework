import numpy as np, pandas as pd
import os
J=os.environ.get('DATASETS_DIR','Datasets-master')+'/'
def csv(n,**k): return pd.read_csv(J+n,header=None,**k)
def last(d,pos=None):
    y=d.iloc[:,-1]; X=d.iloc[:,:-1]
    return X,(y==pos).astype(int) if pos is not None else y
DEV=['abalone','banknote','winewhite','adult','breast','digits','phishing','HI','Hdma','MedExp']
HOLD=['winered','phoneme','german','pima','mammography','banana','segment','VietNamI','DoctorContacts','Workinghours',
 'turnout','Benefits','Schooling','Computers','diamonds','Males','Wages','Yogurt','Catsup','Treatment','nlschools',
 'flchain','nwtco','mdvis','SLID','Star']
# (pydataset name, target column, positive rule, dropped columns)
PD={'HI':('HI','whi','yes',[]),'Hdma':('Hdma','deny','yes',[]),'MedExp':('MedExp','med','med',[]),
 'VietNamI':('VietNamI','pharvis','pos',[]),'DoctorContacts':('DoctorContacts','mdu','pos',[]),
 'Workinghours':('Workinghours','hours','pos',[]),'turnout':('turnout','vote',1,[]),'Benefits':('Benefits','ui','yes',[]),
 'Schooling':('Schooling','wage76','med',['lwage76']),'Computers':('Computers','price','med',[]),
 'diamonds':('diamonds','price','med',[]),'Males':('Males','union','yes',['nr']),'Wages':('Wages','union','yes',[]),
 'Yogurt':('Yogurt','choice','yoplait',['id']),'Catsup':('Catsup','choice','heinz32',['id']),
 'Treatment':('Treatment','treat',True,[]),'nlschools':('nlschools','lang','med',[]),
 'flchain':('flchain','death',1,['futime','chapter']),'nwtco':('nwtco','rel',1,['seqno','edrel']),
 'mdvis':('mdvis','numvisit','pos',[]),'SLID':('SLID','wages','med',[]),'Star':('Star','tmathssk','med',['treadssk'])}
def _p(n,t,rule,drop=()): PD[n]=(n,t,rule,list(drop))
_p('bfeed','pc3mth',1); _p('pneumon','bweight',1); _p('Chile','vote','Y'); _p('Mroz','work','yes',['hoursw','wagew'])
_p('medpar','died',1); _p('rwm1984','docvis','pos'); _p('DoctorAUS','doctorco','pos'); _p('Cracker','choice','nabisco',['id'])
_p('Fishing','mode','charter',['catch']); _p('Heating','depvar','gc',['idcase']); _p('Kakadu','answer','yy',['lower','upper'])
_p('Ketchup','Ketchup.choice','heinz',['Ketchup.hid','Ketchup.id']); _p('LaborSupply','lnhr','med',['id'])
_p('PSID','earnings','med',['intnum','persnum']); _p('RetSchool','wage76','med'); _p('Tobacco','stobacco','pos')
_p('UnempDur','censor1',1,['censor2','censor3','censor4']); _p('vote92','vote','Clinton'); _p('voteincome','vote',1,['year'])
_p('bioChemists','art','pos'); _p('Participation','lfp','yes'); _p('OFP','ofp','med')
FRESH=['bfeed','pneumon','Chile','Mroz','medpar','rwm1984','DoctorAUS','Cracker','Fishing','Heating','Kakadu','Ketchup',
 'LaborSupply','PSID','RetSchool','Tobacco','UnempDur','vote92','voteincome','bioChemists','Participation','OFP']
_p('rwm5yr','docvis','pos',['id','hospvis']); _p('movies','rating','med',['title','votes','r1','r2','r3','r4','r5','r6','r7','r8','r9','r10'])
_p('VerbAgg','r2','Y',['resp']); _p('Tuna','Tuna.choice','skw',['Tuna.hid','Tuna.id']); _p('mexico','vote88',1)
_p('MunExp','expend','med',['id']); _p('Forbes2000','profits','med',['name','rank']); _p('BudgetFood','wfood','med')
_p('BudgetItaly','wfood','med',['whouse','wmisc']); _p('BudgetUK','wfood','med',['wfuel','wcloth','walc','wtrans','wother'])
_p('Aids2','status','D',['death']); _p('Train','choice','choice1',['id','choiceid']); _p('colon','status',1,['id','time','study','etype'])
_p('azpro','los','med'); _p('mid','conflict',1); _p('Snmesp','i','med',['firm']); _p('SumHes','sr','med'); _p('quakes','mag','med')
_p('GaltonFamilies','childHeight','med',['family']); _p('kidtran','delta',1,['obs']); _p('dietox','Weight','med',['Pig','Litter']); _p('Cigar','sales','med')
FRESH2=['rwm5yr','movies','VerbAgg','Tuna','mexico','MunExp','Forbes2000','BudgetFood','BudgetItaly','BudgetUK','Aids2',
 'Train','colon','azpro','mid','Snmesp','SumHes','quakes','GaltonFamilies','kidtran','dietox','Cigar']
def load(n):
    """Returns numeric X, raw target, rule ('med' is thresholded on the training part)."""
    rule=None
    if n in PD:
        from pydataset import data as R
        src,t,rule,drop=PD[n]; d=R(src).drop(columns=drop).dropna()
        y=d.pop(t); X=d
        if rule=='pos': y=(y>0).astype(int)
        elif rule!='med': y=(y==rule).astype(int)
    elif n=='abalone': X,y=last(csv('abalone.csv')); y=(y>=10).astype(int)
    elif n=='banknote': X,y=last(csv('banknote_authentication.csv'))
    elif n in ('winewhite','winered'):
        X,y=last(csv('winequality-%s.csv'%n[4:],sep=',')); y=(y>=6).astype(int)
    elif n=='adult': X,y=last(csv('adult-all.csv',skipinitialspace=True,na_values='?').dropna(),'>50K')
    elif n=='phoneme': X,y=last(csv('phoneme.csv'))
    elif n=='german': X,y=last(csv('german.csv'),2)
    elif n=='pima': X,y=last(csv('pima-indians-diabetes.csv'))
    elif n=='mammography': X,y=last(csv('mammography.csv',quotechar="'")); y=(y.astype(int)==1).astype(int)
    elif n in ('breast','digits'):
        from sklearn import datasets as S
        d=S.load_breast_cancer() if n=='breast' else S.load_digits()
        X=pd.DataFrame(d.data); y=pd.Series((d.target>=5).astype(int) if n=='digits' else d.target)
    else:
        from river import datasets as rv
        cls={'phishing':rv.Phishing,'banana':rv.Bananas,'segment':rv.ImageSegments}[n]
        rows=list(cls()); X=pd.DataFrame([r[0] for r in rows]); y=pd.Series([r[1] for r in rows])
        if n=='segment': y=y.isin(['brickface','sky','foliage']).astype(int)
        else: y=y.astype(int)
    # Keep the first occurrence of each feature vector, preserving file order.
    X=X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c]=X[c].astype(str)
    keep=~X.duplicated()
    X=X.loc[keep].reset_index(drop=True)
    y=np.asarray(y,float)[keep.to_numpy()]
    if len(X)>8000:
        i=np.random.default_rng(1).choice(len(X),8000,replace=False)
        X,y=X.iloc[i].reset_index(drop=True),y[i]
    return X,y,rule


def encode(frame, train, *, archived=False):
    """Fit categories on training rows. The archived mode reproduces the original CSVs."""
    X=frame.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            fit=X[c] if archived else X[c].iloc[train]
            levels=sorted(fit.unique())
            X[c]=pd.Categorical(X[c], categories=levels).codes  # unseen = -1
    return X.to_numpy(float)
