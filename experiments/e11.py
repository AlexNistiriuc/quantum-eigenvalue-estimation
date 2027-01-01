from h2 import *
# distance between two levels (exact distribution, averaged over 40 positions of the phase on the grid)
m=8;N=256;seps=[.5,1,1.5,2,2.5,3,3.5,4,5,6,8,10];Q={k:[] for k in names};MX=[]
for g in seps:
    a={k:[] for k in names}
    for d in np.linspace(-.49,.49,40):
        f0=(100+d)/N;p=.7*pu.qpe_probability(f0,np.arange(N),N)+.3*pu.qpe_probability(f0+g/N,np.arange(N),N)
        k=int(p.argmax());ph={'peak':k/N,'neighbour_mean':pu.neighbour_phase(p,k),'fit':pu.fit_phase(p,k),'global_mean':float(np.arange(N)@p/N)}
        for n in names:a[n].append((ph[n]-f0)*N)
    for n in names:Q[n].append(float(np.sqrt(np.mean(np.square(a[n])))))
    MX.append(max(map(abs,a['fit'])))
print({k:np.round(v,3).tolist() for k,v in Q.items()});print('max fit',np.round(MX,3))
# LiH
DL=json.load(open(REPO/"molecules/LiH_sto-3g_qubit_hamiltonian_lighter.json"));q=DL['qubit_hamiltonian'];HL=build_h_from_qubit_hamiltonian(q);EL,VL=np.linalg.eigh(HL);hI=pu.identity_coefficient(q);L=pu.pauli_lambda(q)
print({k:v for k,v in DL.items() if k!='qubit_hamiltonian'})
cx=lambda q:sum(2*(sum(c!='I' for c in s)-1)+2 for s in q if set(s)!={'I'});print('CNOT per passo H2',cx(QH),'LiH',cx(q),'stringhe',len(QH),len(q))
from qpe.qpe_code.run_from_molecule import pauli_string_to_matrix
PM=[(s,float(np.real(complex(c))),pauli_string_to_matrix(s)) for s,c in q.items()]
def UL(t,r):
    U=np.eye(256,dtype=complex)
    for s,c,P in PM:
        x=c*t/r;U=np.cos(x)*U-1j*np.sin(x)*(P@U)
    return np.linalg.matrix_power(U,r)
out={}
for nm,E,V,HH,h,Lam,qq,f in(('H2',E2,V2,H2,HI2,L2,QH,UT),('LiH',EL,VL,HL,hI,L,q,UL)):
    lim=np.pi/Lam;t=.95*lim;gap=min(e-E[0] for e in E if e-E[0]>1e-6);ms=int(np.ceil(np.log2(3*2*np.pi/(t*gap))))
    hf,_=pu.hf_bitstring(len(next(iter(qq))),(D if nm=='H2' else DL)['n_orbs'],(D if nm=='H2' else DL)['n_elec']);w=abs(V[int(hf,2),0])**2
    Ue=(V*np.exp(-1j*E*t))@V.conj().T;sh={r:1000*(pu.trotter_diagnostics(f(t,r),Ue,V[:,[0]],t,h)['effective_energy']-E[0]) for r in(1,2,3,4,6,10)}
    print(nm,'tau',round(t,4),'limite',round(lim,4),'gap',round(gap,4),'livelli',len(np.unique(np.round(E,6))),'m>=3 passi',ms,'HF',hf,round(w,4),'shift r',{k:round(v,3) for k,v in sh.items()})
    best=None
    for m in range(8,18):
        hs=1000*np.pi/2**m/t
        if hs>=1:continue
        for r in range(1,60):
            s=1000*(pu.trotter_diagnostics(f(t,r),Ue,V[:,[0]],t,h)['effective_energy']-E[0]) if r<=12 or nm=='LiH' and r<=20 else sh[10]*100/r**2
            if hs+abs(s)<=1:break
        c=(2**m-1)*r*cx(qq)
        if best is None or c<best[3]:best=(m,r,2**m-1,c)
        if m>=14:break
    out[nm]=dict(tau=t,limit=lim,gap=gap,levels=len(np.unique(np.round(E,6))),m3=ms,w=float(w),best=best,cx=cx(qq));print('  per 1 mHa (m,r,app,CNOT)',best)
# how many runs to find the peak in the least favourable case
rng=np.random.default_rng(0);q0=.5*0+.9693*pu.qpe_probability((100+.5)/N,np.arange(N),N)+.0307*pu.qpe_probability(200.3/N,np.arange(N),N);q0/=q0.sum()
for n in(5,10,20,50):print(n,'prob moda su uno dei due punti vicini',np.mean([rng.multinomial(n,q0).argmax() in(100,101) for _ in range(4000)]))
print('memoria stato 46 qubit PB',2**46*16/1e15,'50:',2**50*16/1e15,'FCI propano TB',1.31e12*8/1e12)
json.dump(dict(seps=seps,Q=Q,sys=out),open(OUT/'e11.json','w'),indent=1)
