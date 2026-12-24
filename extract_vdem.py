import pyreadr,sys
r=pyreadr.read_r(sys.argv[1]); d=list(r.values())[0]
d=d[(d.year>=1999)]
c=[x for x in d.columns if x.startswith(('v2sm','v2cacamps','v2x_corr','v2x_polyarchy','v2x_regime','v2eltype','v2xel_elecparl','v2xel_elecpres','e_regionpol','v2ca'))]
d[['country_name','country_text_id','year']+c].to_pickle('vdem.pkl')
print(d.shape,d.year.max(),len(c)); print([x for x in c if x.count('_')==0]); print([x for x in c if x.startswith('v2cacamps')])
