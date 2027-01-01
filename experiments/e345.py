from common import *
S=10000
def Uq(t):return unitary(H8,t)
res={}
# --- test 3
M,T=6,.6;N=2**M;grid=pu.phase_to_energy(np.arange(N)/N,T,HI8)
def shares(c,levels):
    lv=sorted(levels);b=[(lv[i]+lv[i+1])/2 for i in range(len(lv)-1)];g=np.digitize(grid,b);return [float(c[g==i].sum()/c.sum()) for i in range(len(lv))]
t3={}
for nm,co,sd in(('two',{0:.7,3:.3},300),('three',{0:.5,3:.3,6:.2},301)):
    psi=sum(np.sqrt(w)*V8[:,j] for j,w in co.items());c=sample(psi,Uq(T),M,S,sd);q=theory(E8,V8,psi,T,M)
    t3[nm]=dict(weights=list(co.values()),measured=shares(c,[E8[j] for j in co]),theory=shares(q*1e4,[E8[j] for j in co]),chi2_p=chi2_p(c,q),counts=c.tolist(),mean=float(grid@c/S),H=float(sum(w*E8[j] for j,w in co.items())))
    print(nm,{k:v for k,v in t3[nm].items() if k!='counts'})
psi2=np.sqrt(.7)*V8[:,0]-1j*np.sqrt(.3)*V8[:,3];c2=sample(psi2,Uq(T),M,S,302);print('fase relativa -i: p',chi2_p(c2,theory(E8,V8,psi2,T,M)),shares(c2,[E8[0],E8[3]]),'teoria identica',np.allclose(theory(E8,V8,psi2,T,M),theory(E8,V8,np.sqrt(.7)*V8[:,0]+np.sqrt(.3)*V8[:,3],T,M)))
t3['phase']=dict(measured=shares(c2,[E8[0],E8[3]]),counts=c2.tolist())
# --- test 4
t4={}
for t in(.6,1.0):
    r=[]
    for j in range(8):
        c=sample(V8[:,j],Uq(t),8,S,400+int(10*t)*10+j);r.append(float(pu.phase_to_energy(c.argmax()/256,t,HI8)))
    t4[str(t)]=r;print('tau',t,'finestra',pu.energy_window(t,HI8)[:2],np.round(r,3))
# --- test 5
names=('peak','global_mean','neighbour_mean','fit')
def many(H,E,V,hI,psi,t,m,seeds,Eref):
    U=unitary(H,t);o={k:[] for k in names}
    for sd in seeds:
        e=pu.compute_estimates(sample(psi,U,m,S,sd),t,hI,E_ref=Eref)
        for k in names:o[k].append(e[k]['error'])
    return o
t5={}
for m in(5,7):
    al={k:[] for k in names}
    for j in range(8):
        o=many(H8,E8,V8,HI8,V8[:,j],.6,m,range(5000+1000*m+100*j,5020+1000*m+100*j),E8[j])
        for k in names:al[k]+=o[k]
    st=2*np.pi/2**m/.6;t5[f'pure{m}']={k:[float(np.sqrt(np.mean(np.square(v)))),float(np.max(np.abs(v)))] for k,v in al.items()};print('puri m',m,{k:(round(v[0],4),round(v[1],4),'passi %.3f'%(v[0]/st)) for k,v in t5[f'pure{m}'].items()},'passo',round(st,4))
    psi=np.sqrt(.7)*V8[:,0]+np.sqrt(.3)*V8[:,3];o=many(H8,E8,V8,HI8,psi,.6,m,range(20000+m*100,20020+m*100),E8[0]);t5[f'mix{m}']={k:[float(np.sqrt(np.mean(np.square(v)))),float(np.max(np.abs(v)))] for k,v in o.items()};print('misto m',m,{k:(round(v[0],4),round(v[1],4),'passi %.3f'%(v[0]/st)) for k,v in t5[f'mix{m}'].items()})
json.dump(dict(t3=t3,t4=t4,t5=t5),open(OUT/'e345.json','w'),indent=1)
