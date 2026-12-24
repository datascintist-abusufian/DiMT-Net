exec(open('common.py').read())
import pickle
P=pickle.load(open('a3.pkl','rb'));DD={b:load(b) for b in range(1,6)}
rng=np.random.default_rng(42);NB=5000
def ctry(b): return pd.factorize(DD[b]['ISO_val'])
def boot_mats(E,codes,G,W):  # E: sq err n x3
    S=np.zeros((G,3));np.add.at(S,codes,E);c=np.bincount(codes,minlength=G);return np.sqrt((W@S)/(W@c)[:,None]).mean(1)
W={}
allc=sorted(set(sum([list(DD[b]['ISO_val']) for b in DD],[])));ix={c:i for i,c in enumerate(allc)};G=len(allc)
WW=rng.multinomial(G,np.ones(G)/G,size=NB).astype(float)
# planted signal
d=DD[5];Fx=lambda s,ix:select_features(d['X_'+s],ix).reshape(len(d['X_'+s]),-1).astype(float)
a,v=Fx('train',C),Fx('val',C);b_,w=Fx('train',ACT+DIS+C),Fx('val',ACT+DIS+C)
dg_tr,dg_te=d['X_train'][:,-1,:6].astype(float),d['X_val'][:,-1,:6].astype(float)
A1=np.c_[np.ones(len(a)),a];co=np.linalg.lstsq(A1,dg_tr,rcond=None)[0];rt=dg_tr-A1@co;re=dg_te-np.c_[np.ones(len(v)),v]@co
print('share of digital variance not explained by history+controls',(rt.var(0)/dg_tr.var(0)).round(3))
sd=d['Delta_train'].std(0);cd=np.array([ix[c] for c in d['ISO_val']]);W2=WW[:2000];rec=[]
r2=np.random.default_rng(8)
def one(q,nnrun,wt,sgn):
    s=rt@wt;m,k=s.mean(),s.std();st,se=(s-m)/k,(re@wt-m)/k;c=np.sqrt(q/(1-q))*sd*sgn
    Dt=d['Delta_train']+c*st[:,None];Yt=d['Y_val']+c*se[:,None];pr=d['Previous_val']
    def fc(ix,xa,xv,ep):
        if not nnrun: return pr+Ridge(alpha=10,solver='svd').fit(xa,Dt).predict(xv)
        return np.mean([predict_network(*(lambda r:(r[0],select_features(d['X_val'],ix),pr,r[3]))(train_network(select_features(d['X_train'],ix),Dt,d['Aux_train'],sdd,False,ep))) for sdd in(42,123)],0)
    p1=fc(C,a,v,3);p2=fc(ACT+DIS+C,b_,w,4);x=boot_mats((Yt-p1)**2,cd,G,W2)-boot_mats((Yt-p2)**2,cd,G,W2)
    g=rm(Yt,p1)-rm(Yt,p2);return g,100*g/rm(Yt,pr),np.quantile(x,.025)>0
for nnrun,R,qs in((False,200,[.075,.10,.15]),(True,20,[.075,.10])):
    for q in qs:
        o=[]
        for i in range(R):
            wt=r2.standard_normal(6);sg=r2.choice([-1,1],3);o.append(one(q,nnrun,wt,sg))
            if q==0:break
        o=np.array(o,float);rec.append(dict(Model='GRU' if nnrun else 'Ridge',Planted_share=q,Reps=len(o),Mean_gain=o[:,0].mean(),Mean_gain_pct=o[:,1].mean(),Detected=o[:,2].mean()));print(rec[-1],flush=True)
pd.DataFrame(rec).to_csv('planted_signal_high.csv',index=False)
