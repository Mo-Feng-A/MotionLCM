"""X6. Existing val joint caches only; no 263D round trip, training or generation."""
import os
import time
START = time.time()
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import datetime
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np
import scipy
from scipy.signal import butter, sosfiltfilt, correlate, correlation_lags
from g0a_stats import motion_metrics, synthetic_motion_self_check
from x1_metrics import hf_ratio
from x5_speed import cluster_draws, motion_metrics as foot_metrics

GATE = 'b057b1d2b1999e5880cdeeae59563da634fd9121'
FREQ = (3,4,5,6,8)
SOS = {f:butter(4,f,fs=20,btype='lowpass',output='sos') for f in FREQ}
BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'x6-20261213'
REPO = BASE.parent / 'mofeng-latent'
SOURCE = BASE / 'x4-20261213/val/B'
DEADLINE = datetime.datetime.fromisoformat('2026-12-13T00:58:30+08:00').timestamp()


def check(ok, text):
    if not ok:
        raise ValueError(text)


def budget():
    if time.time() >= min(START+3600, DEADLINE):
        raise TimeoutError("X6 wall limit")


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as file:
        for buf in iter(lambda: file.read(2**20),b''):
            h.update(buf)
    return h.hexdigest()


def save(name, obj):
    dst = OUT / name
    check(not dst.exists(), 'will not overwrite '+name)
    tmp=dst.with_suffix('.part')
    tmp.write_bytes((json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
    tmp.replace(dst)


def git(*args):
    return subprocess.check_output(['git',*args])


def low(x,f):
    # Even reflection: reflect samples about both endpoints, without repeating them.
    return sosfiltfilt(SOS[f],x,axis=0,padtype='even',padlen=15)


def self_test():
    n = 400
    t = np.arange(n)/20
    a,b = np.sin(2*np.pi*t),np.sin(16*np.pi*t)
    x = a+b
    y = low(x,5)
    def amp(z,f):
        return float(2*abs(np.dot(z,np.exp(-2j*np.pi*f*t)))/n)
    lo,hi = [amp(y,f)/amp(x,f) for f in (1,8)]
    def lag(z):
        return int(correlation_lags(n,n)[np.argmax(correlate(y,z))])
    v = dict(samples=n,fs=20,synthetic='sin(2*pi*t) + sin(16*pi*t), 20 seconds, no trimming',
             amplitude_ratio_1Hz=lo,amplitude_ratio_8Hz=hi,
             lag_vs_input_frames=lag(x),lag_vs_1Hz_frames=lag(a))
    v['passed'] = bool(hi<.1 and abs(lo-1)<=.02 and lag(x)==0 and lag(a)==0)
    return v


def match(gaps,target):
    # Higher cutoff wins exact ties. Values are never rounded for matching.
    return min(FREQ, key=lambda f:(abs(gaps[f]-target), -f))


def contact_verdict(sk,cs):
    if sk<0 and cs<0:
        return '教师收尾在接触上优于同等平滑'
    if sk>=0 and cs>=0:
        return '同等平滑在接触上不差于教师收尾'
    return '两项不一致'


def recovery_verdict(sk,cs):
    if sk>=.8 and cs>=.8:
        return '接触上的修正主要落在 5 Hz 以上'
    if sk<.5:
        return '滑脚的改善不只来自高频'
    return '只报告比例'


def description(v):
    check(np.isfinite(v).all() and len(v)==1001,'invalid distribution')
    return dict(point=float(v[0]),ci90=np.quantile(v[1:],[.05,.95]).tolist())


def render_arrays(d):
    return {k:description(v) for k,v in d.items()}


def load_inputs():
    protocol='pilots/x6-joint-smoothing/GATE.md'
    pinned=git('-C',str(REPO),'show',GATE+':'+protocol)
    check((REPO/protocol).read_bytes().replace(b'\r\n',b'\n')==pinned,'changed X6 gate')
    manifest=json.loads(git('-C',str(REPO),'show',GATE+':experiments/x4-20261213/val/B/generation.json'))
    check(manifest['split']=='val' and manifest['seed']==1234 and manifest['sample_count']==1400
          and manifest['status']=='complete','source protocol')
    rows,inputs={},{}
    for label in ('GT','S4','S4-E-99','T50'):
        [arm]=[r for r in manifest['runs'] if r['id']==label]
        path=SOURCE/(label+'.npz')
        check(arm['seed']==1234 and arm['samples']==1400 and path.stat().st_size==arm['cache']['bytes']
              and sha(path)==arm['cache']['sha256'],'cache or seed mismatch '+label)
        inputs[label]=dict(path=path.relative_to(BASE).as_posix(),sha256=sha(path))
        with np.load(path,allow_pickle=False) as z:
            if label=='GT':
                ids,lengths=z['ids'],z['lengths']
                check(len(ids)==1400 and ids.tolist()==sorted(set(ids.tolist())),'X6 IDs')
                check(lengths.min()>=40 and lengths.max()<200 and np.all(lengths%4==0),'lengths')
            np.testing.assert_array_equal(ids,z['ids'])
            np.testing.assert_array_equal(lengths,z['lengths'])
            xyz=z['joints']
            check(xyz.shape==(1400,lengths.max(),22,3),'joint shapes')
            rows['E-99' if label=='S4-E-99' else label]=xyz
    config=dict(gate=GATE,gate_sha256=hashlib.sha256(pinned).hexdigest(),code_commit=git('rev-parse','HEAD').decode().strip(),
        started=datetime.datetime.fromtimestamp(START).astimezone().isoformat(),budget_s=3600,
        split='val',seed=1234,records=1400,base_clusters=700,device='CPU',fps=20,inputs=inputs,
        new_generation=False,training=False,reconstruction=False,workers=0,
        code_sha256={n:sha(Path(n)) for n in ('x6_joint.py','x1_metrics.py','g0a_stats.py','x5_speed.py')},
        command=[sys.executable,'-X','utf8','-u','x6_joint.py'],python=platform.python_version(),
        numpy=np.__version__,scipy=scipy.__version__,cutoffs_hz=FREQ,
        filter='Butterworth order 4, SOS forward/backward, even reflection of 15 valid frames on both ends; all global coordinates including root. No padding data used.',
        sos={str(k):v.tolist() for k,v in SOS.items()},dtype='float64',
        bootstrap='Shared 1000 RandomState(1234) base + mirror draws; 5/95 percentiles; recompute GT in each draw. Primary intervals conditional on the single observed match. Resampled cutoff histogram is descriptive.',
        displacement='Euclidean difference from S4 pooled over all valid frames and 22 joints. For relative coordinates subtract joint 0 independently from each pose. Also report equal record mean.',
        contact='Pooled same-foot contact transitions, including zero horizontal speed. Frame contact threshold 0.05 m above sequence minimum over four feet; skate when >0.025m in any contacting foot.',
        matching='Nearest absolute difference to raw E-99 val jerk_gap, ties favor higher f')
    return rows,ids,lengths,config


def smooth(x,lens,f):
    y=np.zeros(x.shape,dtype=np.float64)
    for i,n in enumerate(lens):
        if i%100==0:
            budget()
        y[i,:n]=low(x[i,:n].astype(np.float64,copy=False),f)
    return y


def metrics(x,lens):
    vals=motion_metrics(x,lens)
    vals['hf_ratio']=hf_ratio(x,lens)
    counts=np.zeros(len(lens),dtype=np.int64)
    sums=np.zeros(len(lens))
    for n in np.unique(lens):
        ix=np.where(lens==n)[0]
        f=foot_metrics(x[ix,:n].astype(np.float64))
        np.testing.assert_allclose(f['skate_ratio'],vals['skate_ratio'][ix],atol=1e-12,rtol=0)
        counts[ix],sums[ix]=f['count'],f['pooled']
    vals.update(count=counts,speed_sum=sums)
    return vals


def displacement(x,y,lens,ix):
    def summarize(root_relative):
        total=[]
        for i,n in enumerate(lens):
            d=x[i,:n].astype(float)-y[i,:n]
            if root_relative:
                d=d-d[:,:1,:]
            total.append(np.linalg.norm(d,axis=-1).sum()/22)
        total=np.asarray(total)
        return dict(pooled_m=description(total[ix].sum(1)/lens[ix].sum(1)),
                    equal_record_mean_m=description((total/lens)[ix].mean(1)))
    return dict(global_xyz=summarize(False),root_relative=summarize(True))


def aggregate(m,ix,gt):
    q50,q90=np.quantile(m['jerk'][ix],[.5,.9],axis=1)
    hf=np.median(m['hf_ratio'][ix],axis=1)
    counts=m['count'][ix].sum(1)
    check(counts.min()>0,'zero contact transitions')
    result=dict(jerk_med=q50,jerk_p90=q90,hf_ratio=hf,contact_speed=m['speed_sum'][ix].sum(1)/counts,
                contact_transitions=counts,**{k:m[k][ix].mean(1) for k in ('skate_ratio','contact_cover','mean_speed')})
    if gt is None:
        gt=result
    log=np.log(q50/gt['jerk_med'])
    result.update(jerk_log_ratio=log,jerk_gap=abs(log),jerk_p90_ratio=q90/gt['jerk_p90'],hf_over_gt=hf/gt['hf_ratio'])
    return result


def run():
    budget()
    OUT.mkdir(exist_ok=True)
    check(not (OUT/'self_check.json').exists(),'no repeated evaluation')
    check(match({f:1. for f in FREQ},1.)==8 and recovery_verdict(.8,.8).startswith('接触')
          and recovery_verdict(.5,.79)=='只报告比例' and contact_verdict(0,0).startswith('同等')
          and contact_verdict(-.1,0)=='两项不一致','predicate regression')
    checks=self_test()
    save('self_check.json',dict(filter=checks,motion=synthetic_motion_self_check()))
    print('self test',checks,flush=True)
    check(checks['passed'],'filter self-test failed')
    src,ids,lens,config=load_inputs()
    save('config.json',config)
    ix=np.vstack([np.arange(len(ids)),cluster_draws(ids)])
    values={}
    def measure(key,x,source=None):
        budget()
        raw=metrics(x,lens)
        if source:
            with np.load(SOURCE/(source+'.npz'),allow_pickle=False) as f:
                for k in ('jerk','skate_ratio','contact_cover','mean_speed','hf_ratio'):
                    np.testing.assert_allclose(raw[k],f[k],rtol=0,atol=1e-10)
        values[key]=aggregate(raw,ix,values.get('GT'))
        print('measured',key,round(time.time()-START,2),flush=True)
    for k,x in src.items():
        measure(k,x,'S4-E-99' if k=='E-99' else k)
    s4,teacher=src['S4'],src['E-99']
    for f in FREQ:
        measure(f'S4-LP{f}',smooth(s4,lens,f))
    target=values['E-99']['jerk_gap']
    gaps={f:values[f'S4-LP{f}']['jerk_gap'] for f in FREQ}
    stars=[match({f:gaps[f][i] for f in FREQ},t) for i,t in enumerate(target)]
    star=stars[0]
    fs=f'S4-LP{star}'
    y=smooth(s4,lens,star)
    np.savez(OUT/'fstar.npz',ids=ids,lengths=lens,joints=y,fstar_hz=star)
    disp={k:displacement(data,s4,lens,ix) for k,data in [('E-99',teacher),(fs,y)]}
    del y
    changes={k:values['E-99'][k]-values[fs][k] for k in ('skate_ratio','contact_speed','hf_over_gt','jerk_gap','jerk_log_ratio')}
    for k in ('mean_speed','contact_cover'):
        changes[k+'_relative']=values['E-99'][k]/values[fs][k]-1
    ci=render_arrays(changes)
    b=dict(matched_hz=star,arm=fs,absolute_gap_difference={str(f):float(abs(gaps[f][0]-target[0])) for f in FREQ},
           bootstrap_match_counts={str(f):stars[1:].count(f) for f in FREQ},difference_E_minus_matched=ci,
           displacements_from_s4=disp,verdict=contact_verdict(*(ci[m]['ci90'][1] for m in ('skate_ratio','contact_speed'))),
           fstar_cache_sha256=sha(OUT/'fstar.npz'))
    for ref in ('GT','T50'):
        measure(ref+'-matched',smooth(src[ref],lens,star))
    delta=teacher.astype(float)-s4
    dl=smooth(delta,lens,5)
    dh=delta-dl
    check(float(np.abs(dl+dh-delta).max())<1e-12,'decomposition error')
    del delta
    measure('S4+high',s4+dh)
    del dh
    measure('S4+low',s4+dl)
    del dl
    c={}
    for m in ('skate_ratio','contact_speed','jerk_gap'):
        den=values['S4'][m]-values['E-99'][m]
        check(np.min(abs(den))>1e-12,'undefined recovery '+m)
        c[m]=dict(denominator=description(den),min_absolute_denominator=float(np.min(abs(den))),
                  nonpositive_bootstrap_denominators=int(np.sum(den[1:]<=0)),
                  **{part:description((values['S4'][m]-values['S4+'+part][m])/den) for part in ('low','high')})
    c['verdict']=recovery_verdict(c['skate_ratio']['high']['point'],c['contact_speed']['high']['point'])
    budget()
    save('result.json',dict(status='complete',split='val',seed=1234,records=1400,config_sha256=sha(OUT/'config.json'),
         rows={name:render_arrays(v) for name,v in values.items()},B_prime=b,C_prime=c,seconds=time.time()-START))
    print('f*',star,b['verdict'],c['verdict'],flush=True)


if __name__=='__main__':
    run()
