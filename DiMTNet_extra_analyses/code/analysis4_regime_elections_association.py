s_=open('analysis1_rater_and_uncertainty.py').read(); s_=s_[:s_.index("base=s[['act']")]; exec(s_)
from scipy.stats import t as T
vv=pd.read_pickle('vdem.pkl')
print([c for c in vv if c.startswith(('v2x_regime','v2xel_elec'))]);vv['year']=vv.year.astype(int)
g=vv[['country_text_id','year','v2x_regime']].rename(columns={'country_text_id':'iso3','v2x_regime':'reg'});g['year']+=1
s=s.merge(g,on=['iso3','year'],how='left')
el=vv[['country_text_id','year','v2xel_elecparl','v2xel_elecpres']].rename(columns={'country_text_id':'iso3','v2xel_elecparl':'ep','v2xel_elecpres':'epr'})
s=s.merge(el[['iso3','year','ep','epr']],on=['iso3','year'],how='left');s['elec']=((s.ep.fillna(0)>0)|(s.epr.fillna(0)>0)).astype(float)
print('missing lag regime',s.reg.isna().sum(),'dem share',(s.reg>=2).mean().round(3),'election share',s.elec.mean().round(3))
bad=s.reg.isna().values;s['dem']=(s.reg>=2).astype(float)
if bad.any():
    print('dropping none; missing set via current regime'); cur=vv.set_index(['country_text_id','year']).v2x_regime
    s.loc[bad,'dem']=[float(cur.get((i,y),0)>=2) for i,y in zip(s.iso3[bad],s.year[bad])]
def group(o,G,sample=None):
    a=s.act.values;q=s[G].values;X=np.c_[a*q,a*(1-q),q,s[CT].values];b,se=fit(s[o].values,X)
    X2=np.c_[a*q,a,q,s[CT].values];b2,se2=fit(s[o].values,X2);p=2*T.sf(abs(b2[0]/se2[0]),23)
    return [(b[0],b[0]-tc*se[0],b[0]+tc*se[0]),(b[1],b[1]-tc*se[1],b[1]+tc*se[1]),(b2[0],b2[0]-tc*se2[0],b2[0]+tc*se2[0],p)]
P=[];R=[]
for G,l in(('dem',('democracy','autocracy')),('elec',('election yr','other yr'))):
    for o in O:
        r=group(o,G);P.append(r[2][3]);R.append((G,o,r));print(f'{o:<20}{l[0]} {np.round(r[0],3)}  {l[1]} {np.round(r[1],3)}  diff {np.round(r[2],3)}')
o_=np.argsort(P);h=np.empty(6);m=0
for k,i in enumerate(o_): m=max(m,(6-k)*P[i]);h[i]=min(1,m)
print('Holm diff p',h.round(3))
