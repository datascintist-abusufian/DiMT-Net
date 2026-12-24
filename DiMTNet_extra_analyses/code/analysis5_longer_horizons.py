exec(open('common.py').read())
from multiprocessing import Pool
torch.set_flush_denormal(True)
import pickle
d=load(5); X=np.concatenate([d['X_train'],d['X_val']]);iso=np.concatenate([d['ISO_train'],d['ISO_val']]).astype(str);yr=np.concatenate([d['Year_train'],d['Year_val']])
prev=np.concatenate([d['Previous_train'],d['Previous_val']])
vd=pd.read_pickle('vdem.pkl');vd['year']=vd.year.astype(int)
Yl=pd.DataFrame({'a':vd.v2cacamps,'b':-vd.v2smpolsoc,'c':-vd.v2smpolhate}).set_index(pd.MultiIndex.from_arrays([vd.country_text_id,vd.year]))
AX=pd.DataFrame({'a':-vd.v2smgovdom,'b':-vd.v2smpardom,'c':-vd.v2smfordom}).set_index(Yl.index)
END={2:2012,3:2015,4:2018,5:2021}
def data(h,b):
    ty=yr+h-1; Y=Yl.reindex(pd.MultiIndex.from_arrays([iso,ty])).values
    ok=~np.isnan(Y).any(1); tr=ok&(ty<=END[b]-(h-1)); te=ok&(ty>END[b])&(ty<=END[b]+3)
    k=tr|te; Z=internal_preprocessing(X[k],d['Training_mean'],d['Training_std'],tr[k])[0]
    return Z[tr[k]],Z[te[k]],Y[tr],Y[te],prev[tr],prev[te],ty[tr],ty[te],iso[te],tr
def job(a):
    h,b,s=a;Xa,Xe,Ya,Ye,Pa,Pe,ta,te,ii,tr=data(h,b);D=Ya-Pa;aux=np.zeros_like(D)+np.random.default_rng(0).normal(size=D.shape);fit=ta<=ta.max()-h;stop=ta==ta.max();out=[];EP=[];t0=time.time()
    raw=X[tr];Xi=internal_preprocessing(raw,d['Training_mean'],d['Training_std'],fit)[0]
    for n,ix in SETS.items():
        q=select_features(Xi,ix);_,e,_,_,_=train_network(q[fit],D[fit],aux[fit],s,False,100,(q[stop],Ya[stop],Pa[stop]))
        EP.append(e);m,_,_,sc,_=train_network(select_features(Xa,ix),D,aux,s,False,e);out.append((b,n,s,predict_network(m,select_features(Xe,ix),Pe,sc)))
    print('job',h,b,s,'epochs',EP,round(time.time()-t0),'s',flush=True)
    return out
if __name__=='__main__':
    h=int(sys.argv[1]);t=time.time();R={}
    for b in END:
        Xa,Xe,Ya,Ye,Pa,Pe,ta,te,ii,_=data(h,b);R[('meta',b)]=(Ye,Pe,ii,te,len(Ya))
        for n,ix in SETS.items():
            a,v=[select_features(z,ix).reshape(len(z),-1) for z in(Xa,Xe)]
            R[('Ridge',b,n)]=[Pe+Ridge(alpha=10,solver='svd').fit(a,Ya-Pa).predict(v)]
            R[('Forest',b,n)]=[Pe+RandomForestRegressor(300,max_depth=10,min_samples_leaf=5,max_features=1.0,random_state=42,n_jobs=2).fit(a,Ya-Pa).predict(v)]
        a,v=[select_features(z,[15,16,17]).reshape(len(z),-1) for z in(Xa,Xe)];R[('RidgeHist',b,'F1')]=[Pe+Ridge(alpha=10,solver='svd').fit(a,Ya-Pa).predict(v)]
    print('h',h,'n',[(R[('meta',b)][4],len(R[('meta',b)][0])) for b in END],'ridge F2',[round(rm(R[('meta',b)][0],R[('Ridge',b,'F2')][0]),4) for b in END],flush=True)
    pickle.dump(R,open(f'a5_h{h}.pkl','wb'))
    if h>1:
        with Pool(2) as p:
            for l in p.imap_unordered(job,[(h,b,s) for b in END for s in [42,123,2024,1,2,3,4,5,6,7]]):
                for b,n,s,q in l: R.setdefault(('GRU',b,n),[]).append(q)
    pickle.dump(R,open(f'a5_h{h}.pkl','wb'));print('done',h,round(time.time()-t))
