"""Leg twist measured from the moment the suit was recalibrated, by how far the performer stands from the map's odd spot.
Draws the earlier, newer and combined maps with the recalibration places marked.
Findings: MAGNETIZATION_FINDINGS.md, 2026-12-31.

    python leg_twist_calibration_spot.py MAPS.npz OUT.png        (MAPS.npz from leg_twist_map_sessions.py)"""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from leg_twist_map_sessions import *
if __name__=='__main__':
    if len(sys.argv)!=3: sys.exit(__doc__)
    fs=[(s,f) for s in NEW for f in sorted(glob.glob(A+s+'/*.npz'))]
    with ProcessPoolExecutor(7) as ex: R=list(ex.map(read,[f for _,f in fs]))
    odd=np.array([-.7,-1.7]); rows=[]
    for (s,f),r in zip(fs,R):
        if not r: continue
        for nm,tc,pc,a0,a1,pcs in r[1]:
            for p,u,y in pcs: rows.append((s[:9],nm[:26],pc,p[u],y[u]-a1))
    def grp(r): d=np.linalg.norm(r[2]-odd); return 'on/near odd spot' if d<.5 else 'edge' if d<1. else 'away'
    print('twist (deg, zero = calibration) by place stood: within .5 m of odd spot | .5-1 m | over 1 m ; seconds in brackets')
    for r in sorted(rows,key=lambda r:np.linalg.norm(r[2]-odd)):
        d=np.linalg.norm(r[3]-odd,axis=1); print('%-9s %-27s calibrated %.2f m from it | '%(r[0],r[1],np.linalg.norm(r[2]-odd))+' | '.join('%+5.1f (%3.0f)'%(np.median(r[4][m]),m.sum()/10) if m.sum()>20 else '   -      ' for m in(d<.5,(d>=.5)&(d<1),d>=1)))
    for s in('Subject23','Subject24'):
        q=[r for r in rows if r[0]==s]; far=[r for r in q if np.linalg.norm(r[2]-odd)>=1]; 
        for lab,z in(('calibrated within .7 m',[r for r in q if np.linalg.norm(r[2]-odd)<.7]),('calibrated further',[r for r in q if np.linalg.norm(r[2]-odd)>=.7])):
            if not z: continue
            p=np.concatenate([r[3] for r in z]);y=np.concatenate([r[4] for r in z]);d=np.linalg.norm(p-odd,axis=1); print(s,lab,len(z),'takes:',' | '.join('%+.1f'%np.median(y[m]) if m.sum()>50 else '-' for m in(d<.5,(d>=.5)&(d<1),d>=1)))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    z=np.load(sys.argv[1]); xs,zs=z['xs'],z['zs']; n=len(xs); fig,ax=plt.subplots(1,3,figsize=(17,5),sharey=True)
    for a,k,t in zip(ax,('old','new','all'),('Before: Subjects 9, 19, 20, 22','New: Subjects 21, 23, 24','All together')):
        m=z[k+'_m'].copy(); tm=z[k+'_t']; ok=tm>=5; m-=np.average(m[ok],weights=tm[ok]); m[~ok]=np.nan
        im=a.imshow(m.reshape(n,n),extent=(xs[0],xs[-1],zs[0],zs[-1]),origin='lower',cmap='RdBu_r',vmin=-20,vmax=20,aspect='equal'); a.contour(xs,zs,tm.reshape(n,n),levels=[60],colors='k',linewidths=.8); a.set(title=t,xlabel='tracker x (m)')
        a.plot(*z['cal'].T,'k+',ms=8)
    ax[0].set_ylabel('tracker z (m)'); fig.suptitle('Same-way leg twist by floor position, degrees from the average. Crosses: where the suit was recalibrated. Black line: over 60 s stood there. Blank: under 5 s')
    fig.colorbar(im,ax=ax,label='degrees (+ turns left, seen from above)'); fig.savefig(sys.argv[2],dpi=90,bbox_inches='tight')
