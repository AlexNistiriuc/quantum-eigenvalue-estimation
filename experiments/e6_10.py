from h2 import *
R={}
T=.6;U=unitary(H2,T)
print('== 6');R['t6']=[]
for m in range(5,14):
    o,P,l=many(U,V2[:,0],T,m,range(6000+100*m,6020+100*m));h=1000*np.pi/2**m/T;R['t6'].append(dict(m=m,half=h,peak=o['peak']['rms'],fit=o['fit']['rms'],neigh=o['neighbour_mean']['rms'],P=P,l=l));print(m,'mezzo passo',round(h,3),{k:round(v['rms'],3) for k,v in o.items()},'P',round(P,3),'l',l)
print('== 7');R['t7']={}
M=8;N=256;g=pu.phase_to_energy(np.arange(N)/N,T,HI2)
for i,(nm,psi) in enumerate((('E0',V2[:,0]),('0101',bits('0101')),('1001',bits('1001')),('mix',bits('0101','1001')))):
    lv=[x for x in pu.eigen_levels(E2,V2,psi) if x['weight']>1e-6];c=sample(psi,U,M,S,700+i);q=theory(E2,V2,psi,T,M);es=[x['energy'] for x in lv];b=[(es[a]+es[a+1])/2 for a in range(len(es)-1)];G=np.digitize(g,b)
    me=[float(c[G==a].sum()/S) for a in range(len(es))];th=[float(q[G==a].sum()) for a in range(len(es))];R['t7'][nm]=dict(levels=es,weights=[x['weight'] for x in lv],measured=me,theory=th,p=chi2_p(c,q),counts=c.tolist(),peakE=float(g[c.argmax()]));print(nm,[round(e,4) for e in es],'attesi',[round(x['weight'],4) for x in lv],'mis',np.round(me,4),'teo',np.round(th,4),'p',round(chi2_p(c,q),3),'picco E',round(g[c.argmax()],4))
print('== 8');R['t8']=[]
for t in(.6,1.89):
    Ue=unitary(H2,t)
    for r in(1,2,3,5,10,20):
        d=pu.trotter_diagnostics(UT(t,r),Ue,V2[:,[0]],t,HI2);sh=1000*(d['effective_energy']-E2[0]);R['t8'].append(dict(tau=t,r=r,shift=sh,norm=d['distance_to_exact_spectral']));print(t,r,'spostamento mHa',round(sh,4),'norma',round(d['distance_to_exact_spectral'],5),'sh*r^2',round(sh*r*r,3),'n*r',round(d['distance_to_exact_spectral']*r,4))
for r in(1,2,3,5):
    o,P,l=many(UT(T,r),V2[:,0],T,10,range(8000+100*r,8020+100*r));R.setdefault('t8q',[]).append(dict(r=r,peak=o['peak']['mean'],fit=o['fit']['mean'],fitrms=o['fit']['rms'],l=l));print('QPE m=10 r',r,'picco l',l,'err picco',round(o['peak']['mean'],3),'fit medio',round(o['fit']['mean'],3))
print('== 9');R['t9']=[]
for m in range(5,11):
    o,P,l=many(U,bits('0101'),T,m,range(9000+100*m,9020+100*m));st=2000*np.pi/2**m/T;R['t9'].append(dict(m=m,step=st,**{k:o[k]['rms'] for k in names}));print(m,'passo',round(st,2),{k:(round(v['rms'],3),'%.3f'%(v['rms']/st)) for k,v in o.items()},'dist livelli/passo',round(1000*(E2[13]-E2[0])/st,1))
print('== 10')
qc=trotter_step_circuit(T,3);Uc=Operator(qc).data;St=UT(T/3,1);d=16;ref=np.zeros((32,32),complex);ref[:d,:d]=np.eye(d);ref[d:,d:]=St;print('circuito porta per porta = matrice controllata:',np.abs(Uc-ref).max())
tq=qk.transpile(qc,basis_gates=['cx','rz','sx','x'],optimization_level=0);to=qk.transpile(qc,basis_gates=['cx','rz','sx','x'],optimization_level=3,seed_transpiler=1);print('CNOT per passo, diretto',tq.count_ops()['cx'],'prof',tq.depth(),'| ottimizzato',to.count_ops()['cx'],'prof',to.depth());R['cx']=int(tq.count_ops()['cx']);R['depth']=tq.depth()
sh1=[x for x in R['t8'] if x['tau']==.6 and x['r']==1][0]['shift'];sh189=[x for x in R['t8'] if x['tau']==1.89 and x['r']==1][0]['shift']
from qiskit.circuit.library import QFT
for eps in(50,10,5,1,.5,.1):
    line=[]
    for t,s1 in((.6,sh1),(1.89,sh189)):
        best=None
        for m in range(3,20):
            h=1000*np.pi/2**m/t
            if h>=eps:continue
            r=1
            while h+s1/r**2>eps:r+=1
            ap=2**m-1;cx=ap*r*R['cx'];
            if best is None or cx<best[3]:best=(m,r,ap,cx,ap*t)
        line.append(best)
    R.setdefault('t10',[]).append(dict(eps=eps,a=line[0],b=line[1]));print('eps mHa',eps,'tau .6 (m,r,app,CNOT,tempo)',line[0],'| tau 1.89',line[1])
print('== finale');R['fin']={}
for nm,m,Ux,sd in(('m10 esatta',10,U,1),('m13 esatta',13,U,2),('m13 r=2',13,UT(T,2),3)):
    c=sample(bits('0101'),Ux,m,S,sd);e=pu.compute_estimates(c,T,HI2,E_ref=E2[0],nuc_energy=NUC);R['fin'][nm]={k:e[k] for k in names}|dict(l=e['peak_l'],P=c.max()/S);print(nm,'l',e['peak_l'],'P',c.max()/S,{k:(round(e[k]['energy'],5),round(e[k]['total_energy'],5),round(1000*e[k]['error'],3)) for k in('peak','fit')})
print('HF',H2[5,5].real,'err',1000*(H2[5,5].real-E2[0]),'lambda',L2)
json.dump(R,open(OUT/'e6_10.json','w'),indent=1)
