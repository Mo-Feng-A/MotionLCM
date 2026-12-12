"""Blind evaluation stimuli. Real X4 validation joints only, no regenerated motion or ratings."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
import platform
import random
import secrets
import sys
import time
import numpy as np
import PIL
from PIL import Image
import x5_blind_mf as mf
from x5_blind_render import Camera, framing, W, H, AA, YAW, ELEVATION, BASIS

RUNTIME = Path(__file__).resolve().parents[1]
OUT = RUNTIME / "x5-20261213/E"
DELIVERY = OUT / "review"
VAULT = OUT / "private"
CLIPS = DELIVERY / "clips"
SOURCE = RUNTIME / "x4-20261213/val/B"
REPO = RUNTIME.parent / "mofeng-latent"
SEED = 20261213
SCHEMES = {"GT":"GT", "S4":"S4", "E-99":"S4-E-99", "T50":"T50"}
GATE = "1c57cfdcbea6f5c462c4f1193f7c43d6f2aee637"
GENHASH = "0007d9151659476e2a12bdc8f4ba3de1f0f97036d474396c99395750e99209d8"
CHECKSUM = "1c7a7b44c3270a9ffe0af775fb1dc55befe51efb1989e6fba76aedb5f5429457"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def dump(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024**2), b""):
            h.update(b)
    return h.hexdigest()


def first_caption(path):
    # Same first full caption rule used by g0a_data._first_full_caption.
    for ln in path.read_text(encoding="utf8").splitlines():
        if not ln.strip():
            continue
        text, _, a, b = ln.strip().split("#")
        if all(float(t)==0 or np.isnan(float(t)) for t in (a, b)):
            return text
    raise ValueError("No full caption")


def choose(ids, speeds):
    lo, hi = np.quantile(speeds,[1/3,2/3])
    groups = {"slow":speeds<=lo, "middle":(speeds>lo)&(speeds<=hi), "fast":speeds>hi}
    rng = np.random.Generator(np.random.PCG64(SEED))
    chosen, pairs = [], set()
    for (label, mask), quota in zip(groups.items(), (13,14,13)):
        for i in rng.permutation(np.flatnonzero(mask)):
            key = ids[i].removeprefix("M")
            if key in pairs:
                continue
            chosen.append((int(i), label))
            pairs.add(key)
            quota -= 1
            if not quota:
                break
        require(not quota, "Insufficient unique base records")
    require(len(chosen) == len(pairs) == 40, "Selection error")
    return chosen, {"speed_thresholds_m_s":[float(lo),float(hi)], "strata":{k:int(v.sum()) for k,v in groups.items()}}


def inputs():
    raw_gate = (REPO/"pilots/x5-controls/GATE.md").read_bytes().replace(b"\r\n",b"\n")
    require(hashlib.sha256(raw_gate).hexdigest()==CHECKSUM, "Gate changed")
    gen = read(SOURCE/'generation.json')
    cfg = read(SOURCE/'config.json')
    require(sha(SOURCE/'generation.json') == GENHASH and sha(SOURCE/'config.json') == gen["config"]["sha256"],
            "Unrecognized X4 source")
    require((gen["status"], gen["split"], gen["sample_count"], gen["seed"]) == ("complete","val",1400,1234),
            "Wrong source")
    manifest = {r["id"]:r["cache"] for r in gen["runs"]}
    val = Path(cfg["val_split"]["path"])
    require(val.name=="val.txt" and sha(val)==cfg["val_split"]["sha256"], "Wrong split")
    ids_val = set(val.read_text(encoding="utf8").splitlines())
    motions = {}
    checks = {}
    for method, cache in SCHEMES.items():
        fn = SOURCE/(cache+".npz")
        checks[cache]=sha(fn)
        require(checks[cache]==manifest[cache]["sha256"],"Cache digest mismatch")
        with np.load(fn,allow_pickle=False) as data:
            if method == "GT":
                ids = data["ids"].tolist()
                require(len(ids)==1400 and ids==sorted(set(ids)) and set(ids)<=ids_val, "Unexpected record IDs")
                lengths = data["lengths"]
                speed = data["mean_speed"]
                selected, groups = choose(ids, speed)
            require(data["ids"].tolist()==ids and np.array_equal(lengths,data["lengths"]), "Unpaired cache")
            joints = data["joints"]
            motions[method] = {}
            for i, _ in selected:
                p = joints[i,:lengths[i]].astype(float)
                require(p.shape == (lengths[i],22,3) and np.isfinite(p).all(), "Invalid joints")
                if method=="GT":
                    measured = np.linalg.norm(np.diff(p,axis=0),axis=-1).mean()*20
                    require(abs(measured-speed[i])<1e-10, "GT speed mismatch")
                motions[method][i]=p
    records = []
    for i, label in selected:
        text = val.parent / "texts" / (ids[i]+".txt")
        records.append(dict(index=i, val_id=ids[i], stratum=label, gt_speed=float(speed[i]),
                            frames=int(lengths[i]), caption=first_caption(text), caption_file_sha256=sha(text),
                            camera=framing([rows[i] for rows in motions.values()])))
    return motions, records, dict(**groups, input_sha256=checks, records_sha256=cfg["records_sha256"],
                                  val_sha256=sha(val), generation_sha256=GENHASH)


def plan(records, path):
    if path.is_file():
        value = read(path)
        require(value["records"]==records, "Selection has changed")
        return value
    # Use private randomness, unrelated to the public selection seed.
    jobs, used = [], set()
    for rec in records:
        for method in SCHEMES:
            code = secrets.token_hex(6).upper()
            require(code not in used,"Code collision")
            used.add(code)
            jobs.append(dict(index=rec["index"], method=method, code=code))
    random.SystemRandom().shuffle(jobs)
    value = {"records":records,"jobs":jobs}
    dump(path,value)
    with (VAULT/"mapping.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["code","method","val_id","speed_stratum","frame_count"])
        for j in jobs:
            rec=next(v for v in records if v["index"]==j["index"])
            w.writerow([j["code"],j["method"],rec["val_id"],rec["stratum"],rec["frames"]])
    return value


def make_clip(camera, xyz, dst):
    points = xyz @ BASIS * camera.s + camera.off
    margins = np.minimum(points[:,:,:2], np.array([W,H])*AA - points[:,:,:2]).min() / AA
    require(margins >= 55., "Clipped skeleton")
    reference = {}
    sample_frames = {0,len(xyz)//2,len(xyz)-1}

    def frames():
        for i, pose in enumerate(xyz):
            image = camera.frame(pose)
            if i in sample_frames:
                reference[i] = np.asarray(image.convert("L"))
            yield image
    scratch = OUT / "_scratch" / dst.name
    mf.encode(scratch, frames(), W, H)
    errors = []
    count = 0
    for i, decoded in enumerate(mf.decode(scratch,W,H)):
        count += 1
        if i in sample_frames:
            original = reference[i]
            # Software encoder maps full RGB to limited-range luma.
            mask = original < 180
            require(mask.sum() > 170, "Unrecognizable foreground")
            err = np.abs(np.asarray(decoded)[mask].astype(float) - (16 + original[mask]*(219/255)))
            errors.append(float(np.mean(err)))
    require(count==len(xyz) and len(errors)==3 and max(errors)<27, f"Decode mismatch {count}, {errors}")
    scratch.rename(dst)
    return dict(bytes=dst.stat().st_size, sha256=sha(dst), frames=count, margin_px=float(margins),
                foreground_luma_mae=max(errors))


def main():
    start=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-fstar",action="store_true",required=True,help="Only when B was stopped")
    args=parser.parse_args()
    mask=mf.limit_process()
    for d in (CLIPS,VAULT,OUT/"_scratch"):
        d.mkdir(parents=True, exist_ok=True)
    motions, records, meta=inputs()
    jobs=plan(records,VAULT/"plan.json")["jobs"]
    cfg_path=OUT/"config.json"
    sources={n:sha(Path(__file__).with_name(n)) for n in ("x5_blind.py","x5_blind_mf.py","x5_blind_render.py")}
    cfg = dict(gate=GATE,gate_lf_sha256=CHECKSUM,split="val",generation_seed=1234,seed=SEED,
               quota=[13,14,13],sampling="PCG64. Ascending cache indices in each GT speed tertile. "
               "Linear quantiles, boundary in lower group. Permute slow then middle then fast, skip already "
               "selected base ID or mirror. First full caption per g0a_data.py.",
               blinding="Independent OS randomness. Random 48-bit labels and private shuffled order. Key kept separately.",
               schemes=SCHEMES,unavailable="No matched f* because B was stopped at the round-trip check",
               timestamps="Asia/Shanghai",fps=20,width=W,height=H,projection="Fixed orthographic, y-up",
               camera_yaw_deg=YAW,camera_elevation_deg=ELEVATION,framing="Union across all arms and frames of each record, plus ground. No camera tracking.",
               ground_grid_m=.25, codec="Windows Media Foundation H.264 CPU encoder, RGB32 input",
               verification="Decode every frame to NV12. Check 20fps, frame count, timestamps and dimensions. "
               "Compare foreground luma of first, middle and last frames to source. No subjective scores.",
               cpu_affinity=mask, command=[sys.executable,*sys.argv],platform=platform.platform(),
               python=platform.python_version(),numpy=np.__version__,pillow=PIL.__version__,sources_sha256=sources,**meta)
    if not cfg_path.exists():
        cfg["started_at"]=stamp()
        dump(cfg_path,cfg)
    else:
        old = read(cfg_path)
        require(old["sources_sha256"]==sources, "Cannot resume a different renderer")
    dst=VAULT/"render_receipts.json"
    receipts=read(dst) if dst.exists() else {}
    with mf.session():
        for n, j in enumerate(jobs):
            elapsed = time.monotonic()-start
            require(elapsed<4200 and datetime.now()<datetime(2026,12,13,0,45), "Block E time allowance reached")
            code,index=j["code"],j["index"]
            target=CLIPS/(code+".mp4")
            if code in receipts:
                require(sha(target)==receipts[code]["sha256"],"Rendered file changed")
                continue
            rec=next(v for v in records if v["index"]==index)
            camera=Camera(rec["camera"])
            receipts[code]=make_clip(camera,motions[j["method"]][index],target)
            dump(dst,receipts)
            if (n+1)%8==0 or n==0:
                print(stamp(),n+1,len(jobs),round(time.monotonic()-start,2),flush=True)
    require(len(receipts)==160 and len(list(CLIPS.glob("*.mp4")))==160, "Missing or additional clips")
    rows=list(receipts.values())
    result=dict(status="partial_fstar_unavailable",clips=len(rows),ratings=0,records=len(records),
                distinct_base_ids=len({r["val_id"].removeprefix("M") for r in records}),
                counts={label:sum(r["stratum"]==label for r in records) for label in ["slow","middle","fast"]},
                frames=sum(r["frames"] for r in rows),total_bytes=sum(r["bytes"] for r in rows),
                min_margin_px=min(r["margin_px"] for r in rows),max_luma_mae=max(r["foreground_luma_mae"] for r in rows),
                start=read(cfg_path)["started_at"],render_finished=stamp(),render_validation_wall_s=time.monotonic()-start,
                clip_hashes_sha256=sha(dst),mapping_sha256=sha(VAULT/"mapping.csv"),plan_sha256=sha(VAULT/"plan.json"))
    dump(OUT/"result.json",result)
    print(result)


if __name__=="__main__":
    main()
