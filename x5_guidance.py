"""X5 A. Replay the X4 D origins, match input/noise digests and re-use both teacher caches."""
import time
import datetime as dt
import hashlib
import json
import sys
import subprocess
from pathlib import Path
from copy import copy

STARTED = time.monotonic()
GATE = '1c57cfdcbea6f5c462c4f1193f7c43d6f2aee637'
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent / 'mofeng-latent'
SRC = ROOT / 'x4-20261213/val/D'
OUT = ROOT / 'x5-20261213/A'
SEED = 1234
TIMES = (99, 199, 299)
SCALES = (7.5, 5.0)
METRICS = ('hf_over_gt','jerk_gap','skate_ratio')


def check(value, reason):
    if not value:
        raise ValueError(reason)


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def dump(name, obj):
    p = OUT/name
    tmp = p.with_suffix('.part')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+'\n',encoding='utf8',newline='\n')
    tmp.replace(p)


def pinned(file):
    return subprocess.check_output(['git','-C',str(REPO),'show',GATE+':'+file])


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
        return h.hexdigest()


def load_refs():
    data = {}
    for name in ('generation.json','config.json'):
        doc = json.loads(pinned('experiments/x4-20261213/val/D/'+name))
        check(doc == read(SRC/name), 'X4 archive mismatch '+name)
        data[name] = doc
    m = data['generation.json']
    check(m['seed']==SEED and m['status']=='complete' and m['split']=='val', 'X4 D scope')
    return {r['id']:r for r in m['runs']}, data['config.json']


def clean_prediction(model, conditions, z, w):
    import torch
    from mld.utils.utils import get_guidance_scale_embedding
    check(w in (*SCALES, 13.5) and z.timestep in TIMES, 'unscheduled readout')
    latent = z.latent
    scheduler = copy(model.scheduler)
    scheduler.num_inference_steps = 1
    scheduler.timesteps = torch.tensor([z.timestep], device=latent.device, dtype=torch.long)
    scheduler._step_index = None
    t = scheduler.timesteps[0]
    scales = torch.tensor(w - 1.).repeat(len(latent))
    embed = get_guidance_scale_embedding(scales, embedding_dim=model.denoiser.time_cond_proj_dim).to(latent)
    eps = model.denoiser(sample=scheduler.scale_model_input(latent, t), timestep=t, timestep_cond=embed,
                         encoder_hidden_states=conditions, controlnet_residuals=None)[0]
    return scheduler.step(eps, t, latent).denoised


def run(deadline):
    import torch
    from g0a_run import STUDENT, config_for, load_model, posterior_mean, revision
    from g0a_data import iter_batches, load_records
    from x4_generate import restart, update_digest, sample_base, student_finish, measure_arm, timed
    from x4_generate_assets import assets, record_digest, info
    from mld.utils.utils import set_seed
    rows, old = load_refs()
    cfg = assets(REPO,OUT)
    gate = 'pilots/x5-controls/GATE.md'
    check((REPO/gate).read_bytes().replace(b'\r\n',b'\n')==pinned(gate), 'X5 gate changed')
    set_seed(SEED)
    records = load_records(config_for(STUDENT, OUT, split='val'), split='val')
    check(len(records)==1400 and record_digest(records)==old['records_sha256'],'X4 D record mismatch')
    device = torch.device('cuda')
    batch_size = old['batch_size']
    check(batch_size==32, 'batch size drift')
    config = dict(block='A', gate=GATE, code_commit=revision(), split='val', seed=SEED, batch_size=batch_size,
                  records_sha256=old['records_sha256'], records=1400, workers=0, persistent_workers=False,
                  x4_d_manifest_sha256=digest(SRC/'generation.json'), assets=cfg['assets'],
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                  origins=['A1','S4'], nominal_guidance=SCALES, guidance_embedding=[w-1 for w in SCALES],
                  timesteps=TIMES, reference='X4 D val, conditional teacher and teacher CFG 7.5',
                  procedure='Single clean readout after forward noising. No step chaining. S4 origin unchanged.',
                  source=info(Path(__file__)), deadline_epoch=deadline, argv=sys.argv)
    dump('config.json',config)
    result = dict(status='running', split='val', gate=GATE, seed=SEED, config_sha256=digest(OUT/'config.json'),
                  origins={}, student_runs=[], teacher_caches={})
    dump('generation.json',result)
    for origin in ('A1','S4'):
        for t in TIMES:
            base = f'{origin}-t{t}-'
            for suffix in ('teacher','cfg'):
                name = base+suffix
                row = rows[name]
                check(digest(SRC/(name+'.npz'))==row['cache']['sha256'],'teacher checksum '+name)
                result['teacher_caches'][name]=row['cache']
    check(digest(SRC/'GT.npz')==rows['GT']['cache']['sha256'],'GT checksum')
    result['gt_cache']=rows['GT']['cache']
    model = load_model(STUDENT, device, OUT, split='val')
    limit = time.monotonic() + deadline - time.time()
    with torch.inference_mode():
        for origin in ('A1','S4'):
            starts = {}
            h = hashlib.sha256()
            for batch in iter_batches(records,batch_size):
                if origin=='A1':
                    clean = posterior_mean(model, batch, device)[1] * model.vae_scale_factor
                else:
                    clean = sample_base(model,model.text_encoder(batch['text']),batch,'S4',SEED,0,trace=[])
                starts[tuple(batch['ids'])] = clean
                update_digest(h,clean)
            check(h.hexdigest()==rows['GT' if origin=='A1' else 'S4']['latent_sha256'],'origin mismatch '+origin)
            result['origins'][origin]=h.hexdigest()
            for t in TIMES:
                base = f'{origin}-t{t}-'
                for w in SCALES:
                    ih,nh,zh = (hashlib.sha256() for _ in range(3))
                    name = base+f'w{w:.1f}'
                    verify = [True]
                    def forward(batch,repeat):
                        check(repeat==0, 'unexpected repeat')
                        ids = batch['ids']
                        noisy = restart(model, starts[tuple(ids)], ids, t)
                        update_digest(ih, noisy.latent)
                        update_digest(nh, noisy.noise)
                        cond = model.text_encoder(batch['text'])
                        if verify and verify.pop():
                            check(torch.equal(clean_prediction(model,cond,noisy,13.5),
                                              student_finish(model,cond,noisy,13.5)), 'X4 predictor parity')
                        pred = clean_prediction(model,cond,noisy,w)
                        update_digest(zh,pred)
                        return pred,model.vae.decode(pred/model.vae_scale_factor,batch['mask'].to(device))
                    tic = time.monotonic()
                    arm = measure_arm(model, records, timed(forward,device), OUT, name, mm=False,
                                      calls=1+(origin=='S4')*4, deadline=limit)
                    for ref in ('cfg','teacher','student'):
                        x4 = rows[base+ref]
                        check((ih.hexdigest(),nh.hexdigest())==(x4['input_sha256'],x4['noise_sha256']),
                              'mismatched X4 D input or noise '+name)
                    result['student_runs'].append(dict(id=name, origin=origin,t=t,nominal_w=w,
                        input_sha256=ih.hexdigest(),noise_sha256=nh.hexdigest(),latent_sha256=zh.hexdigest(),
                        x4_predictor_parity_first_batch=True, seconds=time.monotonic()-tic,**arm))
                    dump('generation.json',result)
                    print(name,'matched',flush=True)
    result.update(status='complete',seconds=time.monotonic()-STARTED)
    dump('generation.json',result)


def analyze():
    stats_started = time.monotonic()
    import numpy as np
    from x1_metrics import _clusters
    rows,cfg = load_refs()
    gen = read(OUT/'generation.json')
    check(gen['status']=='complete' and len(gen['student_runs'])==12 and
          gen['config_sha256']==digest(OUT/'config.json'),'incomplete run')
    sources = {**gen['teacher_caches'], 'GT':gen['gt_cache'], **{s['id']:s['cache'] for s in gen['student_runs']}}
    ids = lengths = None
    data = {}
    for key,ref in sources.items():
        path = Path(ref['path'])
        check(path.stem==key and digest(path)==ref['sha256'],'wrong cache '+key)
        with np.load(path,allow_pickle=False) as f:
            if ids is None:
                ids,lengths,text = f['ids'],f['lengths'],f['text_embedding']
            check(len(ids)==1400 and np.array_equal(ids,f['ids']) and np.array_equal(lengths,f['lengths'])
                  and np.array_equal(text,f['text_embedding']), 'cache records '+key)
            data[key] = [f[m].astype('float64') for m in ('hf_ratio','jerk','skate_ratio')]
    clusters = _clusters(ids)
    draws = np.random.RandomState(SEED).randint(len(clusters),size=(1000,len(clusters)))
    idx = np.vstack([np.arange(len(ids)), clusters[draws].reshape(-1,len(ids))])
    def raw(d):
        hf,j,s=d
        return np.asarray([np.median(hf[idx],axis=1), np.median(j[idx],axis=1), s[idx].mean(axis=1)])
    gt = raw(data['GT'])
    def normalize(d):
        f = raw(d)
        return np.vstack((f[0]/gt[0], np.abs(np.log(f[1]/gt[1])), f[2]))
    def describe(vec):
        check(np.isfinite(vec).all(), 'nonfinite result')
        return {m:dict(point=float(v[0]),ci90=np.quantile(v[1:],[.05,.95]).tolist()) for m,v in zip(METRICS,vec)}
    values = {k:normalize(v) for k,v in data.items()}
    expected = read(SRC/'result.json')['rows']
    for k in gen['teacher_caches']:
        for m,row in describe(values[k]).items():
            old=expected[k][m]
            check(np.allclose([row['point'],*row['ci90']],[old['point'],*old['ci90']],rtol=0,atol=1e-7),
                  'teacher aggregate mismatch '+k+' '+m)
    pairs = {}
    for s in gen['student_runs']:
        for ref in ('cfg','teacher'):
            name = s['id']
            other = name.rsplit('-',1)[0]+'-'+ref
            pairs[name+' minus '+other]=describe(values[name]-values[other])
    main = {k:v for k,v in pairs.items() if 'w7.5' in k and k.endswith('cfg')}
    check(len(main)==6 and len(pairs)==24,'contrast count')
    misses = [k for k,v in main.items() if v['hf_over_gt']['ci90'][0]<=0]
    verdict = '不能排除引导的作用' if misses else '引导对齐后，同输入上学生的预测仍多出高频'
    dump('result.json',dict(status='complete',split='val',seed=SEED,base_clusters=len(clusters),
          resampling='1000 original/mirror cluster draws with replacement. Recompute GT in every draw, 5/95 percentiles.',
          estimates='Median HF / GT median HF, absolute log median jerk ratio to GT, sequence-average skate ratio.',
          rows={k:describe(v) for k,v in values.items()},differences=pairs,rule='Six w7.5 minus cfg7.5 HF/GT lower endpoints > 0',
          missed=misses,verdict=verdict,teachers_reproduced=True,seconds=time.monotonic()-stats_started))
    print(verdict,misses,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['start']:
        OUT.mkdir(parents=True,exist_ok=False)
        start = time.time()
        with (OUT/'run.log').open('xb') as log:
            try:
                p = subprocess.run([sys.executable,'-X','utf8','-u','-m','x5_guidance','gpu',str(start+3600)],
                                   stdout=log,stderr=subprocess.STDOUT,timeout=3600)
                status=p.returncode
            except subprocess.TimeoutExpired:
                status='timeout'
        dump('supervisor.json',dict(started=dt.datetime.fromtimestamp(start).astimezone().isoformat(),
             budget_seconds=3600,exit_code=status,seconds=time.time()-start))
        check(status==0,'see run.log')
        analyze()
    elif sys.argv[1:]==['stats']:
        analyze()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='gpu' and 0<float(sys.argv[2])-time.time()<=3600, 'use start')
        run(float(sys.argv[2]))
