exec(open('common.py').read())
import pickle
P=pickle.load(open('a3.pkl','rb'));DD={b:load(b) for b in range(1,6)}
rng=np.random.default_rng(42);NB=5000
def ctry(b): return pd.factorize(DD[b]['ISO_val'])
def boot_mats(E,codes,G,W):  # E: sq err n x3
    S=np.zeros((G,3));np.add.at(S,codes,E);c=np.bincount(codes,minlength=G);return np.sqrt((W@S)/(W@c)[:,None]).mean(1)
base='F2';con=[('Activity only','F2','F2+activity'),('Disinformation only','F2','F2+disinfo'),('Both','F2','F3 (both)'),('Activity | disinfo','F2+disinfo','F3 (both)'),('Disinfo | activity','F2+activity','F3 (both)')]
out=[]
print('RMSE by block');
for f in('Ridge','Forest','GRU'):
    for n in SETS: print(f,n,[round(float(np.mean([rm(DD[b]['Y_val'],q) for q in P[(f,b,n)]])),4) for b in range(1,6)])
print('\nGains by block (x1000)')
W={}
allc=sorted(set(sum([list(DD[b]['ISO_val']) for b in DD],[])));ix={c:i for i,c in enumerate(allc)};G=len(allc)
WW=rng.multinomial(G,np.ones(G)/G,size=NB).astype(float)
def dist(f,b,n):
    Y=DD[b]['Y_val'];cd=np.array([ix[c] for c in DD[b]['ISO_val']])
    pt=np.mean([rm(Y,q) for q in P[(f,b,n)]]);bs=np.mean([boot_mats((Y-q)**2,cd,G,WW) for q in P[(f,b,n)]],0);return pt,bs
DI={k:dist(*k) for k in P};pers={b:rm(DD[b]['Y_val'],DD[b]['Previous_val']) for b in DD};print('persistence',pers)
for f in('Ridge','Forest','GRU'):
    for l,a,c in con:
        g=[DI[(f,b,a)][0]-DI[(f,b,c)][0] for b in range(1,6)];bs=[DI[(f,b,a)][1]-DI[(f,b,c)][1] for b in range(1,6)]
        for nm,pt,x in (('2022-24',g[4],bs[4]),('mean of 5 periods',np.mean(g),np.mean(bs,0))): out.append(dict(Model=f,Contrast=l,Period=nm,Gain=pt,bs=x,blocks=g))
for per in('2022-24','mean of 5 periods'):
    s=[o for o in out if o['Period']==per];Z=np.array([abs(o['bs']-o['bs'].mean())/o['bs'].std(ddof=1) for o in s]).max(0);cr=np.quantile(Z,.95);R=pers[5] if per=='2022-24' else np.mean(list(pers.values()))
    print('\n',per,'simult crit',round(cr,2),'1% margin',round(.01*R,5))
    for o in s:
        x=o['bs'];se=x.std(ddof=1);lo,hi=np.quantile(x,[.025,.975]);l9,h9=np.quantile(x,[.05,.95])
        o.update(CI_low=lo,CI_high=hi,Sim_low=o['Gain']-cr*se,Sim_high=o['Gain']+cr*se,CI90_low=l9,CI90_high=h9,Max_gain_pct=100*h9/R,Equiv_1pct=bool(l9>-.01*R and h9<.01*R),NonSup_1pct=bool(h9<.01*R),Equiv_0p5pct=bool(l9>-.005*R and h9<.005*R))
        print(f"{o['Model']:<7}{o['Contrast']:<22}{1000*o['Gain']:7.2f} [{1000*lo:.2f},{1000*hi:.2f}] sim[{1000*o['Sim_low']:.2f},{1000*o['Sim_high']:.2f}] 90%hi={o['Max_gain_pct']:.2f}% eq1%={o['Equiv_1pct']} <1%={o['NonSup_1pct']} eq.5%={o['Equiv_0p5pct']} pos blocks {sum(q>0 for q in o['blocks'])}/5")
pd.DataFrame(out).drop(columns=['bs']).to_csv('forecast_blocks_and_equivalence.csv',index=False)
# planted signal
d=DD[5];Fx=lambda s,ix:select_features(d['X_'+s],ix).reshape(len(d['X_'+s]),-1).astype(float)
a,v=Fx('train',C),Fx('val',C);b_,w=Fx('train',ACT+DIS+C),Fx('val',ACT+DIS+C)
dg_tr,dg_te=d['X_train'][:,-1,:6].astype(float),d['X_val'][:,-1,:6].astype(float)
A1=np.c_[np.ones(len(a)),a];co=np.linalg.lstsq(A1,dg_tr,rcond=None)[0];rt=dg_tr-A1@co;re=dg_te-np.c_[np.ones(len(v)),v]@co
print('share of digital variance not explained by history+controls',(rt.var(0)/dg_tr.var(0)).round(3))
sd=d['Delta_train'].std(0);cd=np.array([ix[c] for c in d['ISO_val']]);W2=WW[:2000];rec=[]
r2=np.random.default_rng(7)
def one(q,nnrun,wt,sgn):
    s=rt@wt;m,k=s.mean(),s.std();st,se=(s-m)/k,(re@wt-m)/k;c=np.sqrt(q/(1-q))*sd*sgn
    Dt=d['Delta_train']+c*st[:,None];Yt=d['Y_val']+c*se[:,None];pr=d['Previous_val']
    def fc(ix,xa,xv,ep):
        if not nnrun: return pr+Ridge(alpha=10,solver='svd').fit(xa,Dt).predict(xv)
        return np.mean([predict_network(*(lambda r:(r[0],select_features(d['X_val'],ix),pr,r[3]))(train_network(select_features(d['X_train'],ix),Dt,d['Aux_train'],sdd,False,ep))) for sdd in(42,123)],0)
    p1=fc(C,a,v,3);p2=fc(ACT+DIS+C,b_,w,4);x=boot_mats((Yt-p1)**2,cd,G,W2)-boot_mats((Yt-p2)**2,cd,G,W2)
    g=rm(Yt,p1)-rm(Yt,p2);return g,100*g/rm(Yt,pr),np.quantile(x,.025)>0
for nnrun,R,qs in((False,200,[0,.0025,.005,.01,.02,.05]),(True,20,[.005,.01,.02,.05])):
    for q in qs:
        o=[]
        for i in range(R):
            wt=r2.standard_normal(6);sg=r2.choice([-1,1],3);o.append(one(q,nnrun,wt,sg))
            if q==0:break
        o=np.array(o,float);rec.append(dict(Model='GRU' if nnrun else 'Ridge',Planted_share=q,Reps=len(o),Mean_gain=o[:,0].mean(),Mean_gain_pct=o[:,1].mean(),Detected=o[:,2].mean()));print(rec[-1],flush=True)
pd.DataFrame(rec).to_csv('planted_signal.csv',index=False)
