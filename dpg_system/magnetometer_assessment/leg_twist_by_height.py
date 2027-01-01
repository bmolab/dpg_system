"""Does the floor-position twist fade with height? Heading of thigh, shin and foot against the pelvis, both legs averaged,
regressed in unseen takes on one floor map shared by shin and foot. Findings: MAGNETIZATION_FINDINGS.md, 2026-12-30."""
import os; os.environ['OMP_NUM_THREADS']='1'
import sys,glob,numpy as np
sys.path.insert(0,'/Users/drokeby/dpg_system/dpg_system/magnetometer_assessment'); import leg_twist_map as L; C=L.C
from concurrent.futures import ProcessPoolExecutor
B='/Users/drokeby/Projects/BMO_Lab/GRANTS/NFRF_2023/Anonomized_shadow/'
NM=['thigh','shin','foot']
wr=lambda a:(a+180)%360-180
def read(f):
    try:
        t=C.read_take(f); p=t['tracker']
        if p is None or len(p)<2500 or (np.diff(p,axis=0)==0).all(1).mean()>.9: return
    except ValueError: return
    l=C.suit_to_smpl(t['quats']); G=C.world_rotations(l); up=C.legs_upright(G)
    def hd(j): v=G[j].apply([0,0,1.]); return np.degrees(np.arctan2(v[:,1],v[:,0]))
    # heading of the segments about vertical against the pelvis, mean of both legs; opposite = half difference
    h0=hd(0); H=np.stack([np.stack([wr(hd(a)-h0),wr(hd(b)-h0)],1) for a,b in((1,2),(4,5),(7,8))],1)
    for j in(1,2,4,5): up&=G[j].apply([0,0,1.])[:,2].__abs__()<.8
    up&=(abs(H)<100).all((1,2))
    if up[::10].sum()<300: return
    return os.path.basename(f),p[::10][:,[0,2]],up[::10],H[::10].mean(2),(H[::10,:,0]-H[::10,:,1])/2
def analyse(a):
    s,tk=a; tk=[t for t in tk if t]; seen=set(); tk=[t for t in tk if not(t[3][:300].round(2).tobytes() in seen or seen.add(t[3][:300].round(2).tobytes()))]
    if len(tk)<4: return
    at=np.concatenate([t[1][t[2]] for t in tk]); lo,hi=np.floor(np.percentile(at,1,axis=0)/.5)*.5,np.percentile(at,99,axis=0)+.5
    g=np.stack(np.meshgrid(*[np.arange(a,b,.5) for a,b in zip(lo,hi)]),-1).reshape(-1,2)
    X=[];Y=[]
    for t in tk:
        x=L.columns(t[1],g)[t[2]]; y=np.c_[t[3],t[4]][t[2]]; X.append(x-x.mean(0));Y.append(y-y.mean(0))
    num=[];den=[];pv=[]
    for k in range(len(tk)):
        A=np.concatenate([X[i] for i in range(len(tk)) if i!=k]);b=np.concatenate([Y[i] for i in range(len(tk)) if i!=k]); K=A.T@A+.02*len(A)/A.shape[1]*np.eye(A.shape[1])
        w=np.linalg.solve(K,A.T@b); z=X[k]@(w[:,1]+w[:,2])/2; num.append(z@Y[k]);den.append(z@z)          # one common map for shin and foot
        e=((Y[k]-X[k]@w)**2).sum(0); pv.append((e,(Y[k]**2).sum(0)))
    num=np.array(num);den=np.array(den); sl=num.sum(0)/den.sum(); rng=np.random.default_rng(0); N=len(tk)
    bs=np.array([num[i].sum(0)/den[i].sum() for i in rng.integers(0,N,(400,N))])
    e=sum(a for a,_ in pv);d=sum(b for _,b in pv); Yc=np.concatenate(Y)
    return s,N,sl,np.percentile(bs,[5,95],0),(bs[:,2]>bs[:,1]).mean(),100*(1-e/d),Yc.std(0),tk
if __name__=='__main__':
    S=['Subject19','Subject20','Subject22','Subject9_retakes','Subject11_Shaolin_Tai_Chi_60','Subject12_Cai_Li_Fo_Kung_Fu','Subject17_Wing_Chun_Kung_Fu','Subject18']
    fs=[(s,f) for s in S for f in sorted(glob.glob(B+s+'/*.npz')) if 'temp_take' not in f]
    with ProcessPoolExecutor(8) as ex:
        R=list(ex.map(read,[f for _,f in fs])); D={s:[r for (q,_),r in zip(fs,R) if q==s] for s in S}
        out=[o for o in ex.map(analyse,D.items()) if o]
    print('share of the common floor map carried by each sensor (heading against pelvis, both legs averaged), [90% range]; chance foot>shin; % predicted in unseen takes')
    for s,n,sl,ci,pr,ev,sd,tk in out:
        print('%-18s %2d'%(s[:18],n),'  '.join('%s %.2f [%.2f,%.2f]'%(NM[i],sl[i],ci[0][i],ci[1][i]) for i in range(3)),'| foot>shin %.0f%%'%(100*pr),'| predicted',ev[:3].round(0),'opposite-way',ev[3:].round(0))
    print('\nactual heading vs pelvis, both legs averaged, median deg: thigh / shin / foot; by distance from the spot')
    for s,n,sl,ci,pr,ev,sd,tk in out[:4]:
        P=np.concatenate([t[1][t[2]] for t in tk]);Y=np.concatenate([t[3][t[2]] for t in tk]);d=np.linalg.norm(P-[-.7,-1.7],axis=1)
        print('%-18s'%s,'  '.join('%s: %4.0f/%4.0f/%4.0f'%(k,*np.median(Y[m],0)) for k,m in(('<.4m',d<.4),('.4-.8',(d>=.4)&(d<.8)),('.8-1.5',(d>=.8)&(d<1.5)),('>1.5',d>=1.5)) if m.sum()>50))
