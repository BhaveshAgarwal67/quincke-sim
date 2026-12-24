"""Which force makes rollers clump? Compares no electric force, the vertical dipole part
only, and the full force, with and without an 8 mT field. See NOTES.md section 9.
Run:  python3 stage4_force_test.py   (needs stage4_data/A.npz, about 1 minute)
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, multiprocessing as mp, quincke_core as q, interactions as it, stage4_many_rollers as s4
def case(a):
    mode,B,e=a; L=s4.L_A; E=e*1e6
    I=it.Interactions(E,s4.K_C,box=(L,L),electric=mode!='none')
    if mode=='vertical': I.P_xy=0.
    rng=np.random.default_rng(1); pos=s4.grid_start(200,L,L,rng); psi=rng.choice([0.,np.pi],200)
    _,X,_=it.run(pos,psi,10.,s4.DT,E,s4.uniform(B*1e-3),s4.ZERO,I,record_every=40000)
    return mode,B,e,np.mean(it.clusters(X[-1],(L,L))>=3)
if __name__=='__main__':
    I=it.Interactions(.93e6,1.); m=q.m_of_B(.008)
    print('contact force scale nN: magnetic head-tail %.2f  electric in-plane head-tail %.2f'%(6e-7*m*m/(2*q.a)**4*1e9, 6*it.K_E*I.P_xy**2/(2*q.a)**4*1e9))
    A=np.load(HERE+'/stage4_data/A.npz')
    for k in A.files:
        if k.startswith('X_'):
            d=A[k][:,None]-A[k][None]; d-=s4.L_A*np.round(d/s4.L_A); r=np.linalg.norm(d,axis=-1); np.fill_diagonal(r,1); print(k,'closest pair / diameter %.2f'%(r.min()/(2*q.a)))
    c=[(m,B,e) for m in('none','vertical','full') for B in (0,8) for e in (.67,1.01)]
    with mp.Pool(9) as p:
        for r in p.imap(case,c): print(*r[:3],'chained %.0f%%'%(100*r[3]),flush=True)
