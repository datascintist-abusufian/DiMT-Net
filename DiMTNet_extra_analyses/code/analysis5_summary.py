import pickle,numpy as np,pandas as pd
rm=lambda Y,P:np.sqrt(((Y-P)**2).mean(0)).mean()
rows=[];H={h:pickle.load(open(f'a5_h{h}.pkl','rb')) for h in(2,3)}
for h,R in H.items():
    bs_=[2,3,4,5];allc=sorted({c for b in bs_ for c in R[('meta',b)][2]});ix={c:i for i,c in enumerate(allc)};G=len(allc)
    WW=np.random.default_rng(42).multinomial(G,np.ones(G)/G,size=5000).astype(float)
    def bt(E,cd):
        S=np.zeros((G,3));np.add.at(S,cd,E);c=np.bincount(cd,minlength=G);return np.sqrt((WW@S)/(WW@c)[:,None]).mean(1)
    pers={b:rm(R[('meta',b)][0],R[('meta',b)][1]) for b in bs_}
    print('h',h,'persistence',{b:round(x,4) for b,x in pers.items()},'history-only ridge',[round(rm(R[('meta',b)][0],R[('RidgeHist',b,'F1')][0]),4) for b in bs_],'GRU seeds',len(R[('GRU',5,'F2')]))
    for m in('Ridge','Forest','GRU'): print('  ',m,{n:round(np.mean([rm(R[('meta',5)][0],q) for q in R[(m,5,n)]]),4) for n in('F2','F2+activity','F2+disinfo','F3 (both)')})
    for m in('Ridge','Forest','GRU'):
        for l,n in(('Activity','F2+activity'),('Disinfo','F2+disinfo'),('Both','F3 (both)')):
            g=[];B=[]
            for b in bs_:
                Y,_,i,_,_=R[('meta',b)];cd=np.array([ix[c] for c in i])
                z=lambda k:(np.mean([rm(Y,q) for q in R[(m,b,k)]]),np.mean([bt((Y-q)**2,cd) for q in R[(m,b,k)]],0))
                (p0,b0),(p1,b1)=z('F2'),z(n);g.append(p0-p1);B.append(b0-b1)
            for per,G_,x,pp in(('2022-24',g[3],B[3],pers[5]),('4 periods',np.mean(g),np.mean(B,0),np.mean(list(pers.values())))):
                rows.append(dict(h=h,Period=per,Model=m,Inputs=l,Gain=G_,Gain_pct=100*G_/pp,lo=np.quantile(x,.025),hi=np.quantile(x,.975),hi90_pct=100*np.quantile(x,.95)/pp,pers=pp,pos=sum(q>0 for q in g),bs=x))
D=pd.DataFrame(rows)
for k,q in D.groupby(['h','Period']):
    cr=np.quantile(np.array([abs(x-x.mean())/x.std(ddof=1) for x in q.bs]).max(0),.95);sd=np.array([x.std(ddof=1) for x in q.bs]);D.loc[q.index,'simlo']=q.Gain-cr*sd;D.loc[q.index,'simhi']=q.Gain+cr*sd
D['simhi_pct']=100*D.simhi/D.pers
print(D.drop(columns='bs').sort_values(['h','Period']).round(5).to_string(index=False));D.drop(columns='bs').to_csv('analysis5_longer_horizons.csv',index=False)
