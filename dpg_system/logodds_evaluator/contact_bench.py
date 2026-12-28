#!/usr/bin/env python3
"""
Foot-contact benchmark: which foot carries the weight, and when.

    python contact_bench.py [workdir]     (about a minute; default a temp folder)

Optical AMASS takes give the reference (who touches, how the load divides),
worked out with hindsight. Each take is run clean, and degraded to resemble
suit data: planted feet that skate (stiller foot about 0.18 m/s, as in the
Shadow takes), 3 cm of root wander, tracker ringing at impacts and jitter. TUNE takes set the support_balance defaults on 2026-12-21;
judge by the HOLD ones, and don't tune on them.
Delete the workdir to re-run after changing a method.
"""
import sys,os,tempfile,io,glob,contextlib,pickle,numpy as np
sys.path[:0]=['/Users/drokeby/dpg_system','/Users/drokeby/dpg_system/dpg_system/logodds_evaluator']
import muscle_activation_tester as T
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import nnls
from scipy.signal import savgol_filter
from scipy.ndimage import label, gaussian_filter1d
OUT=next((a for a in sys.argv[1:] if not a.startswith('-')),os.path.join(tempfile.gettempdir(),'contact_bench'))
A='/Users/drokeby/dpg_system/AMASS/'
TUNE={'dblkick':'ACCAD/Male2MartialArtsKicks_c3d/G16-  double kick','runturn':'ACCAD/Male2Running_c3d/C11 - run turn left 90','quickside':'ACCAD/Male1Running_c3d/Run C24 - quick side step left','walkturn':'ACCAD/Male2Walking_c3d/B14 -  Walk turn right 45 t2','leap':'ACCAD/Female1Walking_c3d/B18 - walk to leap to walk','zeib':'DanceDB/20140805_NikosMichael/Nikos_Zeibekiko_v2_C3D','stretch':'HUMAN4D/Subject2_Aude/RGB_StretchingTalking_S2_01'}
HOLD={'spinkick':'ACCAD/Male2MartialArtsKicks_c3d/G4 -spinning back kick','runhop':'ACCAD/Male2Running_c3d/C18 - run to hop to walk','sideR':'ACCAD/Male2Walking_c3d/B23 -  side step right','walk':'ACCAD/Female1Walking_c3d/B3 - walk1','dodge':'ACCAD/MartialArtsWalksTurns_c3d/E19 - dodge left t2','happy':'DanceDB/20151003_AndriaMichaelidou/Andria_Happy_v2_C3D','oneleg':'Eyes_Japan_Dataset/kanno/walk-21-one leg-kanno'}
TUNE.update(chacha='SFU/0008/0008_ChaCha001',sideskip='SFU/0005/0005_SideSkip001',xinj='SFU/0018/0018_XinJiang002',trot='SFU/0005/0005_SlowTrot001')
HOLD.update(skipping='SFU/0008/0008_Skipping001',dturns='SFU/0018/0018_DanceTurns001',wushu='SFU/0017/0017_WushuKicks001',jog='SFU/0005/0005_Jogging001')
ALL={**TUNE,**HOLD}; N=1800
def degrade(P,t,fps,seed):
    r=np.random.default_rng(seed); n=len(P); P=P.copy()
    def drift(k,tau,rms):
        x=gaussian_filter1d(r.standard_normal((n+int(6*tau*fps),k)),tau*fps,axis=0)[-n:]; return rms*x/x.std()
    # skating like the suit takes: wandering leg angles, worse while the joint turns, plus a fixed misalignment
    for j in (1,2,4,5,7,8):
        turn=gaussian_filter1d(np.linalg.norm(np.gradient(P[:,3*j:3*j+3],1/fps,axis=0),axis=1),.1*fps)
        P[:,3*j:3*j+3]+=np.radians(1.5)*drift(3,.3,1.)*(.5+np.minimum(turn/1.5,2.))[:,None]+np.radians(4.)*r.standard_normal(3)
    t=t+drift(3,1.5,.03)
    a=savgol_filter(t[:,2],max(5,int(.08*fps)|1),2,deriv=2,delta=1/fps)/9.81; u=np.arange(n)/fps; last=-9
    for i in range(n):
        if a[i]>.5 and i-last>.25*fps and a[i]==a[max(0,i-6):i+7].max():
            last=i; q=np.clip(u-u[i],0,None); t=t+(.007*np.exp(-q/.12)*np.sin(2*np.pi*r.uniform(4,10)*q))[:,None]*np.array([.6,.6,1])
    # root jitter at the level of the suit takes
    from scipy.signal import butter,sosfiltfilt
    for lo,hi,rms in ((8,15,.0012),(15,30,.0008)):
        x=sosfiltfilt(butter(2,[lo,hi],'band',fs=fps,output='sos'),r.standard_normal((n,3)),axis=0); t=t+rms*x/x.std(0)
    return P,t
def cap(a):
    k,deg=a; P,t,fps,b,g=T.load_data(A+ALL[k]+'_poses.npz'); P=P[:N,:72].astype(float); t=np.array(t[:N],float)
    if deg: P,t=degrade(P,t,fps,sum(map(ord,k)))
    import dpg_system.contact_support as cs
    rec=[]; pf=cs.SupportBalanceEstimator.process_frame
    def spy(self,*x,**kw):
        rec.append((tuple(np.copy(v) if isinstance(v,np.ndarray) else v for v in x),{q:np.copy(v) if isinstance(v,np.ndarray) else v for q,v in kw.items()})); return pf(self,*x,**kw)
    cs.SupportBalanceEstimator.process_frame=spy; out={}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for m in ('logodds_valved','support_balance'):
                pr=T.make_processor(fps,b,g); o=T.make_options(fps,contact_method=m,smooth_input_window=0,smooth_trans_window_ms=50.,acc_smooth_window=0,logodds_weight_kinematic=.5,logodds_fe_relief_enable=False); L=[];W=[];Z=[];SD=[]
                from dpg_system.dynamic_frame_evaluator import DynamicFrameEvaluator as D
                for i in range(len(P)):
                    r=pr.process_frame(P[i].reshape(1,24,3).copy(),t[i:i+1],o); L.append(pr.contact_mass[0]/75); W.append(pr.last_world_pos[-1].copy()); Z.append(np.array(pr.prob_prev_com)); SD.append(D.compute_effective_surface_distances(pr._joint_surface_extents,pr._prev_global_rots,np.array([0,1.,0]),num_joints=24))
                out[m]=np.array(L)
    finally: cs.SupportBalanceEstimator.process_frame=pf
    out.update(pos=np.array(W),com=np.array(Z),sd=np.array(SD),fps=fps,rec=rec,ev=None); pickle.dump(out,open(OUT+f'/{k}_{int(deg)}.pkl','wb'))
FT=((10,28,24),(11,29,25))
def clean_runs(m,k,v):
    lab,n=label(m==v)
    for i in range(1,n+1):
        q=np.where(lab==i)[0]
        if len(q)<k and q[0]>0 and q[-1]<len(m)-1: m[q]=not v
    return m
def reference(k):
    """who really touches and carries, from the clean optical take with hindsight"""
    d=pickle.load(open(OUT+f'/{k}_0.pkl','rb')); fps=d['fps']; p=d['pos']; com=d['com']; n=len(p); w=max(5,int(.12*fps)|1)
    # the 50 ms root average delays world positions by ~25 ms; undo it for the reference
    P,t,_,_,_=T.load_data(A+ALL[k]+'_poses.npz'); t=np.array(t[:n],float); from scipy.ndimage import uniform_filter1d
    off=np.stack([t[:,0],t[:,2],-t[:,1]],1)-p[:,0]; p=p+off[:,None]; com=com+off
    touch=[]
    for b,h,toe in FT:
        m=np.zeros(n,bool)
        for j in (b,h,toe):
            y=p[:,j,1]; v=np.linalg.norm(savgol_filter(p[:,j],max(5,int(.05*fps)|1),1,deriv=1,delta=1/fps,axis=0),axis=1)
            still=v<.25
            if still.sum()<5: continue
            # resting height of this point: a gently sloping floor through the low, still samples
            q=still&(y<np.percentile(y[still],25)+.04); X=np.c_[np.ones(n),p[:,j,[0,2]]]; spread=np.ptp(p[q][:,j][:,[0,2]],axis=0).max()
            for _ in range(3):
                if spread>1. : c=np.linalg.lstsq(X[q].T@X[q]+np.diag([0,.02,.02])*q.sum(),X[q].T@y[q],rcond=None)[0]; fl=X@c
                else: fl=np.full(n,np.median(y[q]))
                q2=still&(np.abs(y-fl)<.025); q=q2 if q2.sum()>5 else q
            m|=(y-fl<.02)&(v<.7)
        m=clean_runs(m,.05*fps,False); m=clean_runs(m,.05*fps,True); touch.append(m)
    touch=np.array(touch).T
    acc=savgol_filter(com,w,2,deriv=2,delta=1/fps,axis=0); sup=np.clip(1+acc[:,1]/9.81,0,4)
    bal=com[:,[0,2]]-((com[:,1]-np.percentile(p[:,[10,11],1],5))/np.maximum(9.81+acc[:,1],4))[:,None]*acc[:,[0,2]]
    share=np.zeros((n,2))
    for i in range(n):
        on=np.where(touch[i])[0]
        if len(on)==1: share[i,on[0]]=1
        elif len(on)==2:
            q=[j for f in FT for j in f[:2]]; X=(p[i][q][:,[0,2]]-bal[i]).T
            x,_=nnls(np.vstack([10*np.ones(4),X/.02,.05*np.eye(4)]),np.r_[10.,0,0,np.zeros(4)]); x/=max(x.sum(),1e-9); share[i]=x[:2].sum(),x[2:].sum()
    share=savgol_filter(share,max(3,int(.05*fps)|1),1,axis=0).clip(0,1)
    return fps,touch,share,sup
def feet(L): return np.stack([L[:,[7,10,24,28]].sum(1),L[:,[8,11,25,29]].sum(1)],1)
def events(k,L,R):
    fps,touch,share,sup=R; x=feet(L); warm=int(.7*fps); e={q:[] for q in ('swing','out','on','off','miss','stick','jit','both')}
    ms=lambda f:1000*f/fps
    for f in (0,1):
        c=touch[:,f]; o=touch[:,1-f]; far=gaussian_filter1d(c.astype(float),1,truncate=int(.05*fps))==0
        far=np.convolve(c,np.ones(2*int(.06*fps)+1),'same')==0
        q=far&o; q[:warm]=False; e['swing']+=list(x[q,f])
        # light touch: foot down, true share under 15%, away from its touchdown/lift-off edges
        q=c&o&(share[:,f]<.15); q[:warm]=False; e['out']+=list(np.maximum(0,x[q,f]-share[q,f]*sup[q]))
        want=share[:,f]>.2; got=x[:,f]>.2; lab,n=label(want)
        for i in range(1,n+1):
            r=np.where(lab==i)[0]; a,b=r[0],r[-1]
            if a<warm or b>len(c)-.25*fps or len(r)<.06*fps: continue
            w=int(.2*fps); hit=got[a:b+1].mean()
            if len(r)<.3*fps: e['miss'].append(hit<.3)
            if hit<.3: continue
            # nearest on-edge / off-edge of the method within 200 ms
            ed=np.where(got[1:]&~got[:-1])[0]+1; eo=np.where(~got[1:]&got[:-1])[0]+1
            z=ed[np.abs(ed-a)<=w]; e['on'].append(ms(z[np.abs(z-a).argmin()]-a) if len(z) else (-200 if got[a] else 200))
            z=eo[np.abs(eo-b-1)<=w]; e['off'].append(ms(z[np.abs(z-b-1).argmin()]-b-1) if len(z) else 200)
        lab,n=label(~c)
        for i in range(1,n+1):
            r=np.where(lab==i)[0]
            if r[0]<warm or r[-1]>len(c)-3 or not .07*fps<len(r)<.35*fps: continue
            e['stick'].append(x[r,f].min()>.12)
    e['jit']=list(np.abs(np.diff(x,axis=0)).sum(1)[warm:]*fps/100); return e
def table(name,ev):
    c={q:np.array(sum((e[q] for e in ev),[]),float) for q in ev[0]}
    m=lambda a,f:f(a) if len(a) else np.nan
    print(f"{name:30s} swing load {m(c['swing'],np.mean):.3f} (>.15: {100*m(c['swing']>.15,np.mean):4.1f}%) | light foot excess {m(c['out'],np.mean):.3f} | on ms med {m(c['on'],np.median):4.0f} abs {m(np.abs(c['on']),np.mean):3.0f} early>50 {100*m(c['on']<-50,np.mean):2.0f}% late>50 {100*m(c['on']>50,np.mean):2.0f}% | off med {m(c['off'],np.median):4.0f} abs {m(np.abs(c['off']),np.mean):3.0f} early {100*m(c['off']<-50,np.mean):2.0f}% late {100*m(c['off']>50,np.mean):2.0f}% | quick steps missed {100*m(c['miss'],np.mean):2.0f}% of {len(c['miss'])}, not lifted {100*m(c['stick'],np.mean):2.0f}% of {len(c['stick'])} | flicker {c['jit'].mean():.3f}")
if __name__=='__main__':
    print('work folder',OUT); os.makedirs(OUT,exist_ok=True)
    with ProcessPoolExecutor(8) as ex: None if '--score' in sys.argv else list(ex.map(cap,[(k,d) for k in ALL for d in (0,1) if not os.path.exists(OUT+f'/{k}_{d}.pkl')]))
    R={k:reference(k) for k in ALL}
    for k in ALL: t=R[k][1]; print(k,R[k][0],len(t),'touch L/R/both/none %.2f %.2f %.2f %.2f'%(t[:,0].mean(),t[:,1].mean(),t.all(1).mean(),(~t.any(1)).mean()),'none while supported %.2f'%((~t.any(1))&(R[k][3]>.7)).mean())
    for deg in (0,1):
        for nm,S in (('tune',TUNE),('hold',HOLD)):
            for m in ('logodds_valved','support_balance'): table(f"{['clean','degraded'][deg]} {nm} {m[:12]}",[events(k,pickle.load(open(OUT+f'/{k}_{deg}.pkl','rb'))[m],R[k]) for k in S])
