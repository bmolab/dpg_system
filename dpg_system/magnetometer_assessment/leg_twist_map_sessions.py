"""Do newer sessions improve the new space's leg-twist map? Compares maps from the earlier (OLD) and newer (NEW) sessions,
and lists the mid-take recalibrations: where the performer stood, and the twist before and after.
Findings: MAGNETIZATION_FINDINGS.md, 2026-12-31.

    python leg_twist_map_sessions.py OUT.npz            (OUT.npz is what leg_twist_calibration_spot.py draws)

CUT = stretches to use (s), CAL = recalibration moments (s), both keyed by part of the file path."""
import os; os.environ['OMP_NUM_THREADS']='1'
import sys,glob,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import leg_twist_map as L; C=L.C
from concurrent.futures import ProcessPoolExecutor
A='/Users/drokeby/Projects/BMO_Lab/GRANTS/NFRF_2023/Anonomized_shadow/'
OLD=['Subject9_retakes','Subject19_Tap','Subject20_Chinese_Traditional','Subject22_Flamenco']; NEW=['Subject21_Contortion_Juggling','Subject23_Kathak','Subject24_HipHop']
CUT={'long_dramatic':[(25.5,999)],'Kathak/take_1':[(17.1,279)],'Kathak/take_2':[(27.8,87),(110,160.5),(161,410)],'Kathak/take_3':[(174,999)],'Kathak/take_4':[(0,130.5)],'warm_up_left':[(19.4,324),(324,999)],
'145852':[(16,999)],'153413':[(44.1,83)],'153921':[(25.1,999)],'HipHop/afro_house.npz':[(21.9,999)],'afro_house_2':[(0,19)],'afro_house_3':[(22.4,999)],'final_take':[(46.9,999)],'HipHop/take_4':[(19.6,999)],'HipHop/take_5':[(17.5,999)],'HipHop/take_6':[(29.4,999)],'114601':[(35,101)],
'144820':[(0,161),(161.4,184)],'151400':[(0,5)],'untitled':[]}
CAL={'long_dramatic':25.3,'Kathak/take_1':16.9,'Kathak/take_2':27.6,'Kathak/take_2#':160.8,'warm_up_left':19.2,'145852':15.8,'153413':43.9,'153921':24.9,'HipHop/afro_house.npz':21.7,'afro_house_3':22.2,'final_take':46.7,'HipHop/take_4':19.4,'HipHop/take_5':17.3,'HipHop/take_6':29.2,'114601':34.8,'144820':161.2}
def read(f):
    try:
        t=C.read_take(f); p=t['tracker']
        if p is None or len(p)<1500 or (np.diff(p,axis=0)==0).all(1).mean()>.9: return []
    except ValueError: return []
    l=C.suit_to_smpl(t['quats']); up=C.legs_upright(C.world_rotations(l)); y=C.same_way_twist(l)
    st=np.r_[False,(np.diff(p,axis=0)==0).all(1)]; c=np.convolve(st,np.ones(21),'same'); up=up&(c<20)
    out=[]; cuts=next((v for k,v in CUT.items() if k in f),[(0,9999)])
    for a,b in cuts:
        s=slice(int(a*100),int(b*100),10); u=up[s]
        if u.sum()>=200: out.append((p[s][:,[0,2]],u,y[s]))
    cal=[]
    for k,tc in CAL.items():
        if k.rstrip('#') in f:
            i=int(tc*100); q=p[i-100:i+100][:,[0,2]]
            if len(q)==200: cal.append((os.path.basename(f)[:34],tc,np.median(q,0),np.median(y[i-150:i-20]),np.median(y[i+20:i+150]),[o for o,(a,b) in zip(out,[c for c in cuts]) if 0<=a-tc<1]))
    return out,cal
if __name__=='__main__':
    if len(sys.argv)!=2: sys.exit(__doc__)
    fs=[(s,f) for s in OLD+NEW for f in sorted(glob.glob(A+s+'/*.npz')) if not('temp_take' in f and s in OLD)]
    with ProcessPoolExecutor(7) as ex: R=list(ex.map(read,[f for _,f in fs]))
    D={};K=[];seen=set()
    for (s,f),r in zip(fs,R):
        if not r: continue
        for t in r[0]:
            h=t[2][:200].round(3).tobytes()
            if h in seen: continue
            seen.add(h); D.setdefault(s,[]).append(t)
        K+=[(s,)+c for c in r[1]]
    at=np.concatenate([p[u] for v in D.values() for p,u,_ in v]); lo,hi=np.floor(np.percentile(at,1,axis=0)/.5)*.5,np.percentile(at,99,axis=0)+.5
    g=np.stack(np.meshgrid(*[np.arange(a,b,.5) for a,b in zip(lo,hi)]),-1).reshape(-1,2)
    P=lambda ss:[t for s in ss for t in D.get(s,[])]
    def pr(s,src):
        w=L.fit(P(src),g); rng=np.random.default_rng(0); return L.predicted(D[s],g,w),np.percentile([L.predicted(D[s],g,w,rng) for _ in range(40)],95)
    print('session: pieces, upright minutes, spread of twist | predicted by map of OLD others | of NEW others | of all others   (chance)')
    for s in OLD+NEW:
        if s not in D: print(s,'nothing usable'); continue
        o=[x for x in OLD if x!=s]; n=[x for x in NEW if x!=s]; sd=np.sqrt(np.mean(np.concatenate([L.parts(t,g)[1] for t in D[s]])**2))
        print('%-20s %2d %5.1f min sd %4.1f | '%(s[:20],len(D[s]),sum(t[1].sum() for t in D[s])/600,sd)+' | '.join('%5.1f%% (%.1f)'%pr(s,q) for q in(o,n,o+n)))
    n=90; ext=np.percentile(at,[.3,99.7],axis=0); xs=np.linspace(ext[0,0],ext[1,0],n);zs=np.linspace(ext[0,1],ext[1,1],n); q=np.stack(np.meshgrid(xs,zs),-1).reshape(-1,2); ca=(xs[1]-xs[0])*(zs[1]-zs[0])
    bb=np.exp(-((q[:,None]-g[None])**2).sum(-1)/.5); bb/=bb.sum(1,keepdims=True)+1e-9
    def mp(ss):
        z=P(ss); a=np.concatenate([p[u] for p,u,_ in z]); m=bb@L.fit(z,g); tm=np.array([(np.linalg.norm(a-k,axis=1)<.25).sum() for k in q])/10; return m,tm
    M={k:mp(v) for k,v in(('old',OLD),('new',NEW),('all',OLD+NEW))}
    for k,(m,t) in M.items(): print(k,'floor stood on over 5 s %.1f m2, over 60 s %.1f m2'%((t>5).sum()*ca,(t>60).sum()*ca))
    b=(M['old'][1]>20)&(M['new'][1]>20); x,y=M['old'][0][b],M['new'][0][b]; print('old map against new map where both stood >20 s: %.1f m2, correlation %.2f'%(b.sum()*ca,np.corrcoef(x,y)[0,1]))
    for s in NEW:
        m,t=mp([s]); bb2=(t>10)&(M['old'][1]>20); print('  ',s[:12],'own map vs old map: %.1f m2 shared, correlation %.2f; own map spread %.1f deg, old map there %.1f'%(bb2.sum()*ca,np.corrcoef(m[bb2],M['old'][0][bb2])[0,1],m[bb2].std(),M['old'][0][bb2].std()))
    print('\nrecalibrations: place (x,z), twist before -> after; then over the rest: seen mean twist minus twist at calibration | expected from the map without that session')
    so=[];sp=[]
    for s,nm,tc,pc,a0,a1,pcs in K:
        line='%-12s %-32s %5.1fs (%.2f, %.2f) %5.1f -> %5.1f'%(s[:9],nm,tc,*pc,a0,a1)
        if pcs:
            p,u,y=pcs[0]; w=L.fit(P([k for k in OLD+NEW if k!=s]),g); e=(L.columns(p,g)[u]@w).mean()-(L.columns(np.tile(pc,(2,1)),g)@w)[0]; ob=y[u].mean()-a1; so.append(ob);sp.append(e); line+=' | seen %+5.1f expected %+5.1f'%(ob,e)
        print(line)
    so,sp=map(np.array,(so,sp)); print('correlation seen/expected %.2f over %d; seen spread %.1f expected %.1f'%(np.corrcoef(so,sp)[0,1],len(so),so.std(),sp.std()))
    np.savez(sys.argv[1],xs=xs,zs=zs,cal=np.array([k[3] for k in K]),cs=np.array([k[0] for k in K]),**{k+'_m':v[0] for k,v in M.items()},**{k+'_t':v[1] for k,v in M.items()})
