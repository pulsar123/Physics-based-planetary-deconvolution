"""fitall: blur of a full-frame stack (stack.py) learnt from one solved tile, for all three colours -> data/tf_NAME.npy, read by whole.py.     Settings of the Moon run: tile solution data/fast_moon4m.npz, stack data/stack_moonNAME.npz
usage: fitall.py NAME 0 [sharp|plain [OTHER]]      (NAME of the stack; the second number is not used any more; OTHER: take the tile's position from data/tf_OTHER.npy, needed for a second, weaker capture that was
aligned to the first.  Moon run: fitall.py B4 0;  fitall.py A4 0 sharp B4;  whole.py w3 B4,A4;  finish.py w3 moon crop=170,48,1840,3332)"""
import sys,time; S='data'; sys.path.insert(0,'scripts/fast'); import numpy as np, tilefit as tf, coarse
from concurrent.futures import ThreadPoolExecutor
Z=np.load('data/fast_moon4m.npz'); stat=(Z['stat_0']+Z['stat_1'])/2; pad=[int(v) for v in Z['pad']]; hw=[int(v) for v in Z['crop'][2:]]; tag=sys.argv[1]; k=int(sys.argv[2]); names=sys.argv[3].split(',') if len(sys.argv)>3 else ['sharp']; st=np.load(f'data/stack_moon{tag}.npz'); cg=[1,1,.999,.961,.908,.866,.788]; sc=coarse.RES*535e-9/.2/np.radians(.1052/3600)
def tile(c): x=Z['x'+{1:'',0:'0',2:'2'}[c]].mean(0).astype(float); H,W=x.shape; kk=np.hypot(np.fft.fftfreq(H)[:,None],np.fft.rfftfreq(W)[None]); return np.fft.irfft2(np.fft.rfft2(x)*coarse.curve(kk,sc,cg),s=(H,W))
wbg={0:158/128,1:1.,2:243/128}; out={}
for nm in names:
    st_=st[nm]; G={c:st_.mean(0)[c]-1.10*wbg[c] for c in range(3)}; t=time.time(); (oy,ox),m=(np.load(f'{S}/tf_{sys.argv[4]}.npy',allow_pickle=True).item()['sharp',1]['at'],1) if len(sys.argv)>4 else (lambda r:(r[:2],r[2]))(tf.find(G[1],tile(1),*pad,*hw)); print(tag,nm,'tile at',oy,ox,'%.3f'%m); g=tf.fit(G[1],tile(1),(oy,ox),pad,hw,stat,.2,.465,535e-9,.1052); out[nm,1]=g
    for c,l in ((0,620e-9),(2,465e-9)): print('   colour','RGB'[c]); out[nm,c]=tf.fit(G[c],tile(1),(oy,ox),pad,hw,stat,.2,.465,l,.1052,flip=g['flip'],geo=g['geo'],p0=g['p'])
    for c in (0,2): out[nm,c]['shift']=[float((out[nm,c]['geo'][i]-g['geo'][i])[pad[0]+16:pad[0]+hw[0]-16,pad[1]+16:pad[1]+hw[1]-16].mean()) for i in (0,1)]; print('   ','RGB'[c],'against green: shift',np.round(out[nm,c]['shift'],2))
    print('%.0f s'%(time.time()-t))
np.save(f'{S}/tf_{tag}.npy',out,allow_pickle=True)
