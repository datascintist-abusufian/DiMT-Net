exec(open('common.py').read())
import pickle
P=pickle.load(open('a3.pkl','rb'));DD={b:load(b) for b in range(1,6)}
vv=pd.read_pickle('vdem.pkl');vv['year']=vv.year.astype(int);V=vv.set_index(['country_text_id','year'])
allc=sorted(set(sum([list(DD[b]['ISO_val']) for b in DD],[])));ix={c:i for i,c in enumerate(allc)};G=len(allc)
WW=np.random.default_rng(42).multinomial(G,np.ones(G)/G,size=5000).astype(float)
def bt(E,cd):
    S=np.zeros((G,3));np.add.at(S,cd,E);c=np.bincount(cd,minlength=G);return np.sqrt((WW@S)/(WW@c)[:,None]).mean(1)
def flags(b):
    i=DD[b]['ISO_val'];y=DD[b]['Year_val'];reg=V.v2x_regime.reindex(pd.MultiIndex.from_arrays([i,y-1])).values;e=(np.nan_to_num(V.v2xel_elecparl.reindex(pd.MultiIndex.from_arrays([i,y])).values)>0)|(np.nan_to_num(V.v2xel_elecpres.reindex(pd.MultiIndex.from_arrays([i,y])).values)>0)
    if b==5: print('missing regime',np.isnan(reg).sum())
    return {'Democracies':reg>=2,'Autocracies':reg<2,'Election years':e,'Other years':~e}
F={b:flags(b) for b in DD};rows=[]
for per,bl in(('2022-24',[5]),('5 periods',[1,2,3,4,5])):
  for grp in F[5]:
    N=sum(F[b][grp].sum() for b in bl)
    pers=np.mean([rm(DD[b]['Y_val'][F[b][grp]],DD[b]['Previous_val'][F[b][grp]]) for b in bl])
    for f in('Ridge','Forest','GRU'):
      for l,n in(('Activity','F2+activity'),('Disinfo','F2+disinfo'),('Both','F3 (both)')):
        g=[];B=[]
        for b in bl:
            k=F[b][grp];Y=DD[b]['Y_val'][k];cd=np.array([ix[c] for c in DD[b]['ISO_val'][k]])
            z=lambda m:(np.mean([rm(Y,q[k]) for q in P[(f,b,m)]]),np.mean([bt((Y-q[k])**2,cd) for q in P[(f,b,m)]],0))
            (p0,b0),(p1,b1)=z('F2'),z(n);g.append(p0-p1);B.append(b0-b1)
        x=np.mean(B,0);rows.append(dict(Period=per,Group=grp,N=int(N),Pers=pers,Model=f,Inputs=l,Gain=np.mean(g),lo=np.quantile(x,.025),hi=np.quantile(x,.975),hi90pct=100*np.quantile(x,.95)/pers,gainpct=100*np.mean(g)/pers,bs=x))
D=pd.DataFrame(rows)
for per in D.Period.unique():
    q=D[D.Period==per];cr=np.quantile(np.array([abs(x-x.mean())/x.std(ddof=1) for x in q.bs]).max(0),.95);D.loc[q.index,'simlo']=[r.Gain-cr*r.bs.std(ddof=1) for r in q.itertuples()];D.loc[q.index,'simhi']=[r.Gain+cr*r.bs.std(ddof=1) for r in q.itertuples()]
D['simhi_pct']=100*D.simhi/D.Pers
print(D.drop(columns='bs').round(5).to_string());D.drop(columns='bs').to_csv('analysis4_subgroup_forecasts.csv',index=False)
