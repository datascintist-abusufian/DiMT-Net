exec(open('common.py').read())
from scipy.stats import t as T
v=pd.read_pickle('vdem.pkl').rename(columns={'country_text_id':'iso3'}); v['year']=v.year.astype(int)
rows=[]
for b in (5,):
    d=load(b);mu,sd=d['Training_mean'],d['Training_std'];nm=list(d['Feature_names'])
    for s in('train','val'):
        X=d['X_'+s].astype(float);raw=X[:,:,:18]*sd+mu;raw[X[:,:,18:]>.5]=np.nan
        for k in range(5): rows.append(pd.DataFrame(raw[:,k],columns=nm).assign(iso3=d['ISO_'+s],year=d['Historical_years_'+s][:,k]))
p=pd.concat(rows).drop_duplicates(['iso3','year'])
p=p.merge(v,on=['iso3','year'],how='left',suffixes=('','_v'))
print('panel',p.shape,p.year.min(),p.year.max())
SG={'polar_political':('v2cacamps',1),'polar_society':('v2smpolsoc',-1),'party_hate_speech':('v2smpolhate',-1),'online_media_use':('v2smonex',1),'sm_campaign_use':('v2smcamp',1),'sm_mobilisation_public':('v2smorgavgact',1),'disinfo_government':('v2smgovdom',-1),'disinfo_parties':('v2smpardom',-1),'disinfo_foreign':('v2smfordom',-1)}
for k,(c,s) in SG.items():
    h={'polar_political':'history_polar_political','polar_society':'history_polar_society','party_hate_speech':'history_party_hate_speech'}.get(k,k)
    print('  check',k,'max|diff| vs V-Dem', np.nanmax(abs(p[h]-s*p[c])).round(4)); p[k]=s*p[c]
A=list(SG)[3:6];D=list(SG)[6:];O=list(SG)[:3]
std=lambda x:(x-x.mean())/x.std(ddof=0)
p['act']=sum(std(p[a]) for a in A)/3
CT=['internet_users_pct','ln_gdp_pc','gdp_growth','ln_population','urban_pct','asinh_inflation','v2x_polyarchy','v2x_corr']
if 'v2x_corr_v' in p: p=p.drop(columns=[c for c in p if c.endswith('_v')])
s=p.dropna(subset=O+A+D+CT).sort_values(['iso3','year']).reset_index(drop=True)
g1=pd.Categorical(s.iso3).codes;g2=pd.Categorical(s.year).codes;n=len(s);print('sample',n,s.iso3.nunique(),s.year.nunique())
c=pd.get_dummies(s.iso3,drop_first=True,dtype=float).values;y=pd.get_dummies(s.year,drop_first=True,dtype=float).values;tt=(s.year-2000).values[:,None]/10.
F=np.c_[np.ones(n),c,y,c*tt];Q=np.linalg.qr(F)[0];k0=F.shape[1];M=lambda z:z-Q@(Q.T@z)
def fit(yv,xs,extra=None):
    X=M(np.asarray(xs,float));Y=M(np.asarray(yv,float));B=np.linalg.pinv(X.T@X);b=B@X.T@Y;e=Y-X@b;u=X*e[:,None];K=k0+X.shape[1]
    def mt(g):
        G=g.max()+1;S=np.zeros((G,X.shape[1]));np.add.at(S,g,u);return S.T@S*G/(G-1)*(n-1)/(n-K)
    V=B@(mt(g1)+mt(g2)-mt(g1.astype(int)*1000+g2 if False else pd.factorize(g1.astype(int)*1000+g2)[0]))@B
    return b,np.sqrt(np.diag(V))
tc=T.ppf(.975,s.year.nunique()-1)
def rep(l,yv,X,j=0):
    b,se=fit(yv,X);print(f'  {l:<46}{b[j]:7.3f} [{b[j]-tc*se[j]:.3f}, {b[j]+tc*se[j]:.3f}] p={2*T.sf(abs(b[j]/se[j]),s.year.nunique()-1):.4f}');return b[j],se[j]
base=s[['act']+CT].values
print('MAIN (paper .296/.407/.281)');[rep(o,s[o],base) for o in O]
print('SD-units: outcomes and negative controls (outcome z-scored)')
for o in O: rep(o,std(s[o]),base)
NC={'v2smgovshutcap':'cap. to shut down internet','v2smgovfilcap':'cap. to filter','v2smgovcapsec':'cyber-security capacity','v2smregcap':'cap. to regulate content','v2smdefabu':'defamation abuse','v2smarrest':'arrests for content','v2caacadfree':'(core survey) academic freedom'}
for q,l in NC.items():
    z=s[q];print('   missing',z.isna().sum()) if z.isna().any() else None;rep(l,std(z.fillna(z.mean())),base)
rep('corruption (core index, not in X)',std(s.v2x_corr),s[['act']+CT[:-1]].values)
for q in('gdp_growth','ln_population','urban_pct'): rep('non-expert: '+q,std(s[q]),s[['act']+[x for x in CT if x!=q]].values)
print('ADD four capacity items as rater-drift proxies');W=s[list(NC)[:4]].fillna(s[list(NC)[:4]].mean()).values
for o in O: rep(o,s[o],np.c_[base,W])
print('Joint sources + capacity items')
for o in O:
    rep(o+' act',s[o],np.c_[base,s[D]]);rep(o+' act +cap',s[o],np.c_[base,s[D],W])
print('MEASUREMENT UNCERTAINTY')
rng=np.random.default_rng(1);cols=O+A;sdv={k:s[SG[k][0]+'_sd'].values for k in cols};print('  median posterior sd',{k:round(float(np.nanmedian(x)),3) for k,x in sdv.items()})
yi=s.year.values-2000
for rho in (0,.9,.98):
    R={o:[] for o in O}
    for m in range(200):
        dr={}
        for k in cols:
            e=rng.standard_normal((g1.max()+1,25))
            for j in range(1,25): e[:,j]=rho*e[:,j-1]+np.sqrt(1-rho**2)*e[:,j]
            dr[k]=s[k].values+sdv[k]*e[g1,yi]
        a=sum((dr[k]-s[k].mean())/s[k].std(ddof=0) for k in A)/3
        X=np.c_[a,s[CT]]
        for o in O:
            b,se=fit(dr[o],X);R[o].append((b[0],se[0]))
    for o in O:
        r=np.array(R[o]);mb=r[:,0].mean();se=np.sqrt((r[:,1]**2).mean()+(1+1/200)*r[:,0].var(ddof=1));print(f'  rho={rho} {o:<20}{mb:.3f} [{mb-tc*se:.3f}, {mb+tc*se:.3f}]')
