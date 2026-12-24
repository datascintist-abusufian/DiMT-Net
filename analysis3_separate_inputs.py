exec(open('common.py').read())
from multiprocessing import Pool
SEEDS=[42,123,2024,1,2,3,4,5,6,7]
def nn_fold(a):
    b,s=a;d=load(b);yr=d['Year_train'];fit=yr<yr.max();out=[]
    Xi=internal_preprocessing(d['X_train'],d['Training_mean'],d['Training_std'],fit)[0]
    for n,ix in SETS.items():
        q=select_features(Xi,ix)
        _,e,_,_,_=train_network(q[fit],d['Delta_train'][fit],d['Aux_train'][fit],s,False,100,(q[~fit],d['Y_train'][~fit],d['Previous_train'][~fit]))
        m,_,_,sc,_=train_network(select_features(d['X_train'],ix),d['Delta_train'],d['Aux_train'],s,False,e)
        out.append((b,s,n,e,predict_network(m,select_features(d['X_val'],ix),d['Previous_val'],sc)))
    return out
def nn_fin(a):
    s,ep=a;d=load(5);return [(5,s,n,ep[n],predict_network(*(lambda r:(r[0],select_features(d['X_val'],ix),d['Previous_val'],r[3]))(train_network(select_features(d['X_train'],ix),d['Delta_train'],d['Aux_train'],s,False,ep[n])))) for n,ix in SETS.items()]
if __name__=='__main__':
    t0=time.time();P={}
    with Pool(2) as p:
        r=[x for l in p.imap_unordered(nn_fold,[(b,s) for b in (1,2,3,4) for s in SEEDS]) for x in l]
        ep={n:int(np.floor(np.median([x[3] for x in r if x[2]==n])+.5)) for n in SETS}
        r+=[x for l in p.imap_unordered(nn_fin,[(s,ep) for s in SEEDS]) for x in l]
    print('final epochs',ep,round(time.time()-t0),'s')
    for b in range(1,6):
        d=load(b)
        for n,ix in SETS.items():
            a=select_features(d['X_train'],ix).reshape(len(d['X_train']),-1);v=select_features(d['X_val'],ix).reshape(len(d['X_val']),-1)
            P[('Ridge',b,n)]=[d['Previous_val']+Ridge(alpha=10,solver='svd').fit(a,d['Delta_train']).predict(v)]
            P[('Forest',b,n)]=[d['Previous_val']+RandomForestRegressor(300,max_depth=10,min_samples_leaf=5,max_features=1.0,random_state=42,n_jobs=2).fit(a,d['Delta_train']).predict(v)]
            P[('GRU',b,n)]=[x[4] for x in sorted([x for x in r if x[0]==b and x[2]==n],key=lambda x:x[1])]
    import pickle;pickle.dump(P,open('a3.pkl','wb'));print(round(time.time()-t0),'s')
