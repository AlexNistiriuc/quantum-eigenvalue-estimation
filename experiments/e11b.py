from common import *
names=('peak','global_mean','neighbour_mean','fit')
m=8;N=256;seps=[.5,1,1.5,2,2.5,3,3.5,4,5,6,8,10];l=np.arange(N);out={}
for w in(.7,.8):
    Q={k:[] for k in names};mx=[];wrong=[]
    for g in seps:
        a={k:[] for k in names};bad=0
        for d in np.linspace(-.495,.495,100):
            f0=(100+d)/N;p=w*pu.qpe_probability(f0,l,N)+(1-w)*pu.qpe_probability(f0+g/N,l,N);k=int(p.argmax());ph={'peak':k/N,'neighbour_mean':pu.neighbour_phase(p,k),'fit':pu.fit_phase(p,k),'global_mean':float(l@p/N)}
            bad+=abs(k/N-f0)*N>1.01
            for n in names:a[n].append((ph[n]-f0)*N)
        for n in names:Q[n].append(float(np.sqrt(np.mean(np.square(a[n])))))
        mx.append(float(max(map(abs,a['fit']))));wrong.append(int(bad))
    print(w,{k:np.round(v,3).tolist() for k,v in Q.items()});print('  max fit',np.round(mx,3).tolist(),'livello sbagliato %',wrong);out[str(w)]=Q|dict(maxfit=mx,wrong=wrong)
# critical ratio of the weights, far levels
for r in(2.2,2.4,2.47,2.55,2.7,3):
    w=r/(1+r);bad=0;t=0
    for d in np.linspace(-.5,.5,41):
        for s in(20,20.5,37.3,60-d%1):
            f0=(100+d)/N
            for f1 in(f0+s/N,(100+round(s))/N):
                p=w*pu.qpe_probability(f0,l,N)+(1-w)*pu.qpe_probability(f1,l,N);t+=1;bad+=abs(p.argmax()/N-f0)*N>1.01
    print('rapporto',r,'casi sbagliati',bad,'/',t)
print('pi^2/4',np.pi**2/4);json.dump(dict(seps=seps,Q=out),open(OUT/'e11b.json','w'))
