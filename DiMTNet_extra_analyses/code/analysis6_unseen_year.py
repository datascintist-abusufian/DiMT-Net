exec(open('common.py').read())
from multiprocessing import Pool
torch.set_flush_denormal(True)
v=pd.read_pickle('vdem.pkl');v['year']=v.year.astype(int)
S=pd.DataFrame({'iso':v.country_text_id,'year':v.year,'a1':v.v2smonex,'a2':v.v2smcamp,'a3':v.v2smorgavgact,'d1':-v.v2smgovdom,'d2':-v.v2smpardom,'d3':-v.v2smfordom,'y1':v.v2cacamps,'y2':-v.v2smpolsoc,'y3':-v.v2smpolhate}).set_index(['iso','year'])
S=S[S.index.get_level_values(1)>=2000]
col=list(S.columns);rows=[]
W=S.unstack('year')
for y in range(2005,2026):
    X=np.stack([W.xs(k,axis=1,level=1)[col].values for k in range(y-5,y)],1);Y=W.xs(y,axis=1,level=1)[['y1','y2','y3']].values
    ok=~np.isnan(X).any((1,2))&~np.isnan(Y).any(1);rows.append((X[ok],Y[ok],np.full(ok.sum(),y),W.index.values[ok].astype(str)))
X,Y,yr,iso=[np.concatenate([r[i] for r in rows]) for i in range(4)];P=X[:,-1,6:9]
SE={'History':[6,7,8],'+Activity':[0,1,2,6,7,8],'+Disinfo':[3,4,5,6,7,8],'+Both':list(range(9))}
def split(tr_end,te):
    a=yr<=tr_end;b=np.isin(yr,te);m=X[a].reshape(-1,9).mean(0);s=X[a].reshape(-1,9).std(0);return a,b,((X-m)/s).astype(np.float32)
def job(z):
    te,s,n=z;a,b,Z=split(te-1,[te]);D=Y-P;ix=SE[n];q=Z[a][:,:,ix];f=yr[a]<te-1
    _,e,_,_,_=train_network(np.ascontiguousarray(q[f]),D[a][f],D[a][f],s,False,100,(np.ascontiguousarray(q[~f]),Y[a][~f],P[a][~f]))
    m,_,_,sc,_=train_network(np.ascontiguousarray(q),D[a],D[a],s,False,e);return n,predict_network(m,np.ascontiguousarray(Z[b][:,:,ix]),P[b],sc)
if __name__=='__main__':
    te=2025;a,b,Z=split(te-1,[te]);D=Y-P;print('train',a.sum(),'test',b.sum(),'countries',len(set(iso[b])))
    G=b.sum();WW=np.random.default_rng(42).multinomial(G,np.ones(G)/G,size=5000).astype(float)
    bt=lambda Q:np.sqrt((WW@((Y[b]-Q)**2))/G).mean(1)
    pers=rm(Y[b],P[b]);print('persistence RMSE',round(pers,4),'MAE',round(abs(Y[b]-P[b]).mean(),4),'unchanged share',(abs(Y[b]-P[b])<5e-4).mean().round(3))
    from sklearn.linear_model import LinearRegression as LinR
    ar=np.stack([LinR().fit(P[a][:,[j]],Y[a][:,j]).predict(P[b][:,[j]]) for j in range(3)],1);print('AR1',round(rm(Y[b],ar),4))
    R={}
    for n,ix in SE.items():
        A,B=Z[a][:,:,ix].reshape(a.sum(),-1),Z[b][:,:,ix].reshape(G,-1)
        R['Ridge',n]=[P[b]+Ridge(alpha=10,solver='svd').fit(A,D[a]).predict(B)]
        R['Forest',n]=[P[b]+RandomForestRegressor(300,max_depth=10,min_samples_leaf=5,max_features=1.0,random_state=42,n_jobs=2).fit(A,D[a]).predict(B)]
    with Pool(2) as p:
        for n,q in p.imap(job,[(te,s,n) for n in SE for s in [42,123,2024,1,2,3,4,5,6,7]]): R.setdefault(('GRU',n),[]).append(q)
    out=[]
    for m in('Ridge','Forest','GRU'):
        r0=np.mean([rm(Y[b],q) for q in R[m,'History']]);b0=np.mean([bt(q) for q in R[m,'History']],0)
        for n in SE:
            r=np.mean([rm(Y[b],q) for q in R[m,n]]);x=b0-np.mean([bt(q) for q in R[m,n]],0);out.append((m,n,r,r0-r,x))
    cr=np.quantile(np.array([abs(o[4]-o[4].mean())/o[4].std() for o in out if o[1]!='History']).max(0),.95)
    pd.DataFrame([dict(Model=m,Inputs=n,RMSE=r,Gain=g,Gain_pct=100*g/pers,Sim_low=g-cr*x.std() if n!='History' else np.nan,Sim_high=g+cr*x.std() if n!='History' else np.nan,Upper_pct=100*(g+cr*x.std())/pers if n!='History' else np.nan,Persistence=pers,N=int(G)) for m,n,r,g,x in out]).to_csv('analysis6_unseen_year.csv',index=False)
    for m,n,r,g,x in out: print(f"{m:<7}{n:<10} RMSE {r:.4f}"+('' if n=='History' else f"  gain {g:+.5f} ({100*g/pers:+.2f}%) sim95[{g-cr*x.std():+.5f},{g+cr*x.std():+.5f}] upper {100*(g+cr*x.std())/pers:.2f}%"))
