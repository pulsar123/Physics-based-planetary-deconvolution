"""Moon patch solved with the aberrations known (earlier solution) and a given seeing: no start stage.   refrun.py CONFIG NAME r0A,r0B(cm) [nmax frames per capture] [aberrations from NPZ [its captures in the order used here: 1,0]]"""
import sys, json, time, numpy as np, torch
sys.path[:0]=['scripts','scripts/fast']
import fmfbd as fm, solve
torch.set_grad_enabled(False); t0=time.time(); cf,name,r0=sys.argv[1:4]; r0=[float(v)/100 for v in r0.split(',')]; nmax=int(sys.argv[4]) if len(sys.argv)>4 else None; z=np.load(sys.argv[5] if len(sys.argv)>5 else 'data/fast_moon4m.npz')
cfg=json.load(open(cf)); P=solve.Solve(cfg,log=lambda *a: print(*a,flush=True)); o=P.o; P.stat=o.enc(torch.as_tensor(z['stat'],device='cuda',dtype=torch.float32)); P.typical()
order=[int(v) for v in sys.argv[6].split(',')] if len(sys.argv)>6 else range(9)          # which capture of NPZ belongs to every capture here
for k,c,r in zip(order,P.caps,r0): g_=torch.tensor([P.tavg(c['texp'],q) if q>1 else 1.0 for q in P.ord0],device='cuda'); sd=P.tt.sd*(r/P.tt.r0)**(-5/6)*g_.sqrt(); sd[:2]=P.sd[:2]; c.update(sd=sd,r0=r,av=P.gp.av0(P.gp.r0(torch.as_tensor(z[f'av_{k}'],device='cuda'))))
P.learn(512,3,hold=True); P.sample(20,1000,None); print('patch prepared %.0fs'%(time.time()-t0),flush=True); P.whole(nmax=nmax); [print(c['tag'],'period px / power of the model : frames / slope / unexplained\n'+'\n'.join('  '.join('%6.2f'%v for v in r) for r in P.sols[0].agreement(P.S[0][k],P.x[0].float()).values()),flush=True) for k,c in enumerate(P.caps)]; P.dump(f'data/state_{name}.pt'); P.save(name); print(f'total {time.time()-t0:.0f}s, GPU memory peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB')
