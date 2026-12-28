"""fitall: blur of a full-frame stack (stack.py) learnt from one solved tile, for all three colours -> data/tf_NAME.npy, read by whole.py.     Tile solution: TILE.npz (default data/fast_moon4m.npz), telescope and camera: SETTINGS.json, stack data/stack_moonNAME.npz
usage: fitall.py NAME 0 [sharp|plain [OTHER|- [TILE.npz SETTINGS.json]]]      (NAME of the stack; the second number is not used any more; OTHER: take the tile's position from data/tf_OTHER.npy, needed for a second, weaker capture that was
aligned to the first.  Moon run: fitall.py B4 0;  fitall.py A4 0 sharp B4;  whole.py w3 B4,A4;  finish.py w3 moon crop=170,48,1840,3332)"""
import sys,time; S='data'; sys.path.insert(0,'scripts/fast'); import json, numpy as np, tilefit as tf, coarse
from concurrent.futures import ThreadPoolExecutor
a=sys.argv+[None]*6; Z=np.load(a[5] or 'data/fast_moon4m.npz',allow_pickle=True); C=json.load(open(a[6] or 'scripts/fast/moon2.json')); stat=np.mean([Z[f'stat_{i}'] for i in range(len(Z['tags']))],0); pad=[int(v) for v in Z['pad']]; hw=[int(v) for v in Z['crop'][2:]]; tag=a[1]; names=(a[3] or 'sharp').split(','); other=a[4] if a[4] not in (None,'-') else None; st=np.load(f'data/stack_moon{tag}.npz')
T=C['telescope']; D,eps,pix=T['D'],T['eps'],float(T['pix']); BD=T.get('bands',{}); LAM={c:BD.get(str(c),[b])[0]*1e-9 for c,b in ((0,620.),(1,535.),(2,465.))}; cg=[1,1,.999,.961,.908,.866,.788]; sc=coarse.RES*LAM[1]/D/np.radians(pix/3600)
def zeros(C):          # what has to be added to the mean raw number of every colour to get light: half a step (numbers are rounded down) and the camera's zero level below 0
    c=C['captures'][0]
    if 'cam' in c: return [.5+c['cam']['b'][str(k)]/c['cam']['unit'] for k in range(3)]
    from detector import Detector; wb={**{'0':158,'2':243},**c.get('wbs',{}),'1':c.get('wb',128)}; return [.5+Detector.sv705c(c['setting'],wb[str(k)]).b for k in range(3)]
zero=zeros(C); print('camera: light = mean raw number +',np.round(zero,2),'(R G B)')
def tile(c): x=Z['x'+{1:'',0:'0',2:'2'}[c]].mean(0).astype(float); H,W=x.shape; kk=np.hypot(np.fft.fftfreq(H)[:,None],np.fft.rfftfreq(W)[None]); return np.fft.irfft2(np.fft.rfft2(x)*coarse.curve(kk,sc,cg),s=(H,W))
out={}
for nm in names:
    st_=st[nm]; G={c:st_.mean(0)[c]+zero[c] for c in range(3)}; t=time.time(); (oy,ox),m=(np.load(f'{S}/tf_{other}.npy',allow_pickle=True).item()['sharp',1]['at'],1) if other else (lambda r:(r[:2],r[2]))(tf.find(G[1],tile(1),*pad,*hw)); print(tag,nm,'tile at',oy,ox,'%.3f'%m); assert m>.5,'the solved tile is not in this stack (another piece of the target, or another night)'; g=tf.fit(G[1],tile(1),(oy,ox),pad,hw,stat,D,eps,LAM[1],pix); out[nm,1]=g
    for c,l in ((0,LAM[0]),(2,LAM[2])): print('   colour','RGB'[c]); out[nm,c]=tf.fit(G[c],tile(1),(oy,ox),pad,hw,stat,D,eps,l,pix,flip=g['flip'],geo=g['geo'],p0=g['p'])
    for c in (0,2): out[nm,c]['shift']=[float((out[nm,c]['geo'][i]-g['geo'][i])[pad[0]+16:pad[0]+hw[0]-16,pad[1]+16:pad[1]+hw[1]-16].mean()) for i in (0,1)]; print('   ','RGB'[c],'against green: shift',np.round(out[nm,c]['shift'],2))
    print('%.0f s'%(time.time()-t))
np.save(f'{S}/tf_{tag}.npy',out,allow_pickle=True); json.dump(dict(zero=zero,D=D,eps=eps,pix=pix,lam=[LAM[c] for c in range(3)]),open(f'{S}/tf_{tag}.json','w'))
