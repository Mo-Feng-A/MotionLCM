"""X6 E-prime. Extend X5's four-arm validation-only material without altering its files."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import re
import secrets
import sys
import time
import zipfile

import numpy as np
import openpyxl
import PIL
import x5_blind_mf as mf
from x5_blind_render import Camera, BASIS, H, W, AA, YAW, ELEVATION
from x5_blind_pack import GUIDE, HTML, workbook
from x5_blind import RUNTIME, REPO, SOURCE, SCHEMES, OUT as X5, dump, read, require, sha, stamp

GATE = "b057b1d2b1999e5880cdeeae59563da634fd9121"
GATE_HASH = "4eeb64ec53f6d908ae78614a0030919153779e0fc9926edd5af238448b0e97be"
X5_ZIP = "7f2a3ef4e63aa3c358ea8d0a5d7c0a7ed294403838011a6cf5ab59be80892d43"
PLAN_HASH = "7b8689cd64e4c759153d9da00483ea3791301ac75d7c9df84ed12fd9f685b3e6"
X5_LOG = "ffcf9e199de608131c90d34d4eaaf73d4ce30059cb0eaec43ae506b1dc40f7af"
S4_HASH = "0ad101ce9b1517395f464d0f6cb64093b1de1b4b5d1c46f0e7c2854ef6f98318"
OUT = RUNTIME / "x6-20261213" / "E"
REVIEW, PRIVATE = OUT / "review", OUT / "private"
CLIPS = REVIEW / "clips"
FILTER = "S4-fstar"
COMMON_DATE = (2026, 12, 13, 0, 0, 0)
COMMON_UTC = int(datetime(*COMMON_DATE, tzinfo=timezone.utc).timestamp())
COMMON_MP4 = COMMON_UTC + 2082844800  # MP4 seconds since 1904-01-01


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sources():
    return {s:sha(Path(__file__).with_name(s)) for s in
            ("x6_blind.py","x5_blind.py","x5_blind_mf.py","x5_blind_render.py","x5_blind_pack.py")}


def verify_inputs(args):
    gate = REPO / "pilots/x6-joint-smoothing/GATE.md"
    require(digest(gate.read_bytes().replace(b"\r\n",b"\n"))==GATE_HASH, "X6 GATE changed")
    require((args.npz.resolve()==OUT.parent/"fstar.npz" and sha(args.npz)==args.sha256),
            "Unverified validation-only matched-point artifact")
    require(sha(X5/"review.zip")==X5_ZIP and sha(X5/"private/plan.json")==PLAN_HASH and
            sha(X5/"private/render_receipts.json")==X5_LOG, "X5 source changed")
    x5=read(X5/"private/plan.json")
    old=read(X5/"private/render_receipts.json")
    config=read(X5/"config.json")
    pack=read(X5/"package.json")
    code=sources()
    require(all(code[k]==v for k,v in config["sources_sha256"].items()) and
            code["x5_blind_pack.py"]==pack["package_code_sha256"], "X5 renderer or form changed")
    records=x5["records"]
    require(len(records)==len({v["val_id"].removeprefix("M") for v in records})==40,
            "Duplicated X5 record or mirror")
    require([sum(v["stratum"]==s for v in records) for s in ("slow","middle","fast")]==[13,14,13],
            "Fixed X5 sampling changed")
    require(len(x5["jobs"])==len(old)==160 and set(old)=={j["code"] for j in x5["jobs"]},
            "Incomplete X5 manifest")
    for rec in records:
        require({j["method"] for j in x5["jobs"] if j["index"]==rec["index"]}==set(SCHEMES),
                "X5 method mismatch")
    s4=SOURCE/"S4.npz"
    require(sha(s4)==S4_HASH, "X4 B S4 changed")
    poses={}
    with np.load(s4, allow_pickle=False) as before, np.load(args.npz, allow_pickle=False) as data:
        hz=data["fstar_hz"]
        require(hz.shape==() and hz.dtype.kind in "iu" and int(hz)==args.hz,
                "Different f* than B-prime")
        ids,ls,joints=data["ids"],data["lengths"],data["joints"]
        require(np.array_equal(ids,before["ids"]) and np.array_equal(ls,before["lengths"]) and
                joints.shape==(1400,196,22,3) and joints.dtype==np.float64, "Unpaired validation cache")
        for row in records:
            i=row["index"]
            require(ids[i]==row["val_id"] and int(ls[i])==row["frames"],"X5 sample changed")
            p=joints[i,:ls[i]].copy()
            require(np.isfinite(p).all(),"Invalid filtered coordinates")
            poses[i]=p
    return x5,old,poses,code


def make_plan(x5,hz):
    forbidden={job["code"] for job in x5["jobs"]}
    jobs=[]
    for row in x5["records"]:
        i=row["index"]
        prev={j["method"]:j["code"] for j in x5["jobs"] if j["index"]==i}
        for m in (*SCHEMES,FILTER):
            code=secrets.token_hex(6).upper()
            while code in forbidden:
                code=secrets.token_hex(6).upper()
            forbidden.add(code)
            jobs.append({"code":code,"index":i,"method":m,"x5_code":prev.get(m)})
    random.SystemRandom().shuffle(jobs)
    records={v["index"]:v for v in x5["records"]}
    dump(PRIVATE/"plan.json",dict(records=x5["records"],jobs=jobs,fstar_hz=hz))
    with (PRIVATE/"mapping.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["file","method","val_id","speed_stratum","frames","fstar_hz","old_file"])
        for j in jobs:
            row=records[j["index"]]
            writer.writerow([j["code"]+".mp4",j["method"],row["val_id"],row["stratum"],row["frames"],
                             hz if j["method"]==FILTER else "",j["x5_code"]+".mp4" if j["x5_code"] else ""])
    return records,jobs


def mp4_stamps(data):
    """Return exact date fields and payload ranges by parsing MP4 box boundaries."""
    fields=[]; media=[]
    def boxes(start,end):
        while start<end:
            require(start+8<=end,"Short MP4 box")
            n=int.from_bytes(data[start:start+4],"big")
            kind=data[start+4:start+8]
            payload=start+8
            if n==1:
                n=int.from_bytes(data[payload:payload+8],"big")
                payload+=8
            elif n==0:
                n=end-start
            stop=start+n
            require(payload<=stop<=end,"Invalid MP4 box")
            if kind in (b"moov",b"trak",b"mdia"):
                boxes(payload,stop)
            elif kind in (b"mvhd",b"tkhd",b"mdhd"):
                version=data[payload]
                length=4 if version==0 else 8
                require(version in (0,1) and payload+4+length*2<=stop,"Unknown date format")
                fields.append((kind,payload+4,length))
            elif kind==b"mdat":
                media.append((payload,stop))
            start=stop
    boxes(0,len(data))
    require(sorted(x[0] for x in fields)==[b"mdhd",b"mvhd",b"tkhd"] and media and b"avc1" in data,
            "Expected one H.264 video track")
    return fields,media


def publish_clip(raw,target):
    # Old and new groups otherwise disclose different creation times in players
    # that display MP4 metadata, even if ZIP entry times and names are blinded.
    fields,media=mp4_stamps(raw)
    fixed=bytearray(raw)
    for _,offset,size in fields:
        fixed[offset:offset+2*size]=COMMON_MP4.to_bytes(size,"big")*2
    require(mp4_stamps(fixed)==(fields,media),"Container layout changed")
    before=b"".join(raw[a:b] for a,b in media)
    after=b"".join(fixed[a:b] for a,b in media)
    require(len(before)>0 and after==before,"Media payload changed")
    with target.open("xb") as stream:
        stream.write(fixed)
    os.utime(target,(COMMON_UTC, COMMON_UTC))
    return dict(source_file_sha256=digest(raw),clip_sha256=digest(fixed),bytes=len(fixed),
                mdat_sha256=digest(before),mdat_equal=True)


def render(rec,pose,code):
    camera=Camera(rec["camera"])  # the exact pre-existing view, no refitting
    xy=(pose@BASIS*camera.s+camera.off)[:,:,:2]
    margin=np.minimum(xy, np.array([W,H])*AA - xy).min()/AA
    require(margin>camera.s*.108/AA+3, "New filtered skeleton would be cropped")
    reference={}
    def frames():
        for i,xyz in enumerate(pose):
            img=camera.frame(xyz)
            if i in (0,len(pose)//2,len(pose)-1):
                reference[i]=np.asarray(img.convert("L"))
            yield img
    original=PRIVATE/"original"/(code+".mp4")
    mf.encode(original,frames(),W,H)
    return original.read_bytes(),reference,float(margin)


def verify_clip(target,expected,reference):
    count=0;errors=[]
    for i,image in enumerate(mf.decode(target,W,H)):
        count+=1
        if i in reference:
            a=reference[i]
            mask=a<180
            require(mask.sum()>170, "Missing visible person")
            errors.append(float(np.mean(np.abs(np.asarray(image)[mask].astype(float)-(16+a[mask]*(219/255))))))
    require(count==expected,"Frame count changed")
    if reference:
        require(len(errors)==3 and max(errors)<27,"Excessive decoded foreground error")
    return count, max(errors) if errors else None


def package(jobs,records,old):
    clips=[(j["code"]+".mp4",records[j["index"]]["caption"]) for j in jobs]
    require(len(clips)==len({k for k,_ in clips})==200 and
            all(re.fullmatch("[0-9A-F]{12}\\.mp4",k) and k[:-4] not in old for k,_ in clips),
            "Unmasked or repeated code")
    payload=json.dumps(dict(clips=clips,guide=GUIDE),ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    page=HTML.replace("__DATA__",payload)
    (REVIEW/"index.html").write_text(page,encoding="utf8")
    workbook(REVIEW/"ratings.xlsx",clips)
    (REVIEW/"README.txt").write_bytes((X5/"review/README.txt").read_bytes())
    wb=openpyxl.load_workbook(REVIEW/"ratings.xlsx")
    sheet=wb.active
    require(sheet.max_row==205 and sheet.max_column==7 and
            str(sheet.data_validations.dataValidation[0].sqref)=="D6:G205" and
            all(sheet.cell(n,c).value is None for n in range(6,206) for c in range(4,8)),"Missing blank ratings")
    wb.close()
    public=json.loads(re.search('<script id="data" type="application/json">(.+?)</script>',page,re.S)[1])
    require(set(public)=={"clips","guide"} and public["clips"]==[list(p) for p in clips],"Incorrect public labels")
    require(not any(k+".mp4" in page for k in old),"Old codes exposed")
    names=["README.txt","index.html","ratings.xlsx"]+sorted("clips/"+k for k,_ in clips)
    archive=OUT/"review.zip"
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_STORED) as z:
        for fn in names:
            z.writestr(zipfile.ZipInfo(fn,COMMON_DATE),(REVIEW/fn).read_bytes())
    with zipfile.ZipFile(archive) as z:
        require(z.namelist()==names and z.testzip() is None and
                all(info.date_time==COMMON_DATE for info in z.infolist()),"Invalid ZIP")
        require(all(re.fullmatch("clips/[0-9A-F]{12}\\.mp4",item) for item in names[3:]),"Unexpected ZIP file")
        for name in names[3:]:
            raw=z.read(name)
            fields,_=mp4_stamps(raw)
            require(all(raw[offset:offset+2*size]==COMMON_MP4.to_bytes(size,"big")*2
                        for _,offset,size in fields),"Unblinded dates in archive")
            require(sha(REVIEW/name)==digest(raw),"ZIP data mismatch")
    return dict(filename=archive.name,sha256=sha(archive),bytes=archive.stat().st_size,files=len(names),
                score_range=[1,5],blanks=800,ratings=0,all_controls_blank=True,zip_crc_verified=True,
                zip_common_date=True,mp4_common_date=True,public_map_absent=True,old_codes_reused=0,
                high="less jitter, less skating, higher naturalness, closer caption match")


def main():
    start=time.monotonic()
    started=stamp()
    mask=mf.limit_process(4)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--hz",type=int,required=True,choices=[3,4,5,6,8])
    parser.add_argument("--deadline",required=True,type=datetime.fromisoformat)
    args=parser.parse_args()
    require(args.deadline.tzinfo is not None,"Explicit timezone required")
    def check_time():
        require(time.time()<args.deadline.timestamp() and time.monotonic()-start<3600,"X6 E-prime budget exceeded")
    check_time()
    x5,old,poses,code=verify_inputs(args)
    require(not OUT.exists() or not any(OUT.iterdir()),"Use a fresh E output directory")
    CLIPS.mkdir(parents=True)
    (PRIVATE/"original").mkdir(parents=True)
    records,jobs=make_plan(x5,args.hz)
    cfg=dict(gate=GATE,gate_lf_sha256=GATE_HASH,source_sha256=code,command=[sys.executable,*sys.argv],
             started_at=started,split="val",seed=1234,sample_seed=20261213,selected_records=40,
             source_x5_plan_sha256=PLAN_HASH,source_x5_receipts_sha256=X5_LOG,source_x5_zip_sha256=X5_ZIP,
             input_s4_sha256=S4_HASH,fstar_npz_sha256=args.sha256,fstar_hz=args.hz,
             dataset="X4-B validation IDs in exact cache order. Filtered joints already produced by B-prime.",
             selection="Reuse X5's exact 40 records, prompts, frame counts and per-record camera dictionaries.",
             cpu_affinity=mask,platform=platform.platform(),python=platform.python_version(),
             numpy=np.__version__,pillow=PIL.__version__,openpyxl=openpyxl.__version__,
             projection="Orthographic",yaw=YAW,elevation=ELEVATION,fps=20,width=W,height=H,antialiasing=AA,
             codec="Windows Media Foundation H.264, original X5 renderer and camera",
             masking="200 fresh random 12-digit hex codes, independent secure shuffle. Same public ZIP and "
                     "MP4 creation/modification dates. Only the three MP4 date fields change in existing copies. "
                     "Encoded mdat payloads are compared byte for byte. Private crosswalk is excluded.")
    dump(OUT/"config.json",cfg)
    receipts={}
    with mf.session():
        for n,j in enumerate(jobs,1):
            check_time()
            rec=records[j["index"]]
            src=j["x5_code"]
            if src:
                raw=(X5/"review/clips"/(src+".mp4")).read_bytes()
                require(digest(raw)==old[src]["sha256"] and rec["frames"]==old[src]["frames"],"Changed X5 source")
                ref={}; margin=old[src]["margin_px"]
            else:
                raw,ref,margin=render(rec,poses[rec["index"]],j["code"])
            dest=CLIPS/(j["code"]+".mp4")
            row=publish_clip(raw,dest)
            count,err=verify_clip(dest,rec["frames"],ref)
            receipts[j["code"]]=dict(row,frames=count,margin_px=margin,new=not src,foreground_luma_mae=err)
            if n%20==0:
                print(stamp(),n,len(jobs),round(time.monotonic()-start,2),flush=True)
    dump(PRIVATE/"receipts.json",receipts)
    rows=list(receipts.values())
    added=[r for r in rows if r["new"]]
    require(len(added)==40 and len(rows)==200 and sum(i["frames"] for i in rows)==28140,
            "Unexpected verified clip count")
    require(all({j["method"] for j in jobs if j["index"]==i}==set(SCHEMES)|{FILTER} for i in records),
            "Incomplete method set")
    require(len({r["mdat_sha256"] for r in rows})==200, "Duplicate stream")
    ready=time.monotonic()
    check_time()
    packed=package(jobs,records,old)
    require(sha(X5/"review.zip")==X5_ZIP,"X5 archive changed")
    check_time()
    elapsed=time.monotonic()-start
    packed.update(pack_s=time.monotonic()-ready,finished_at=stamp(),elapsed_s=elapsed)
    result=dict(status="complete",records=len(records),distinct_base_ids=40,counts=[13,14,13],frames=28140,
                methods=[*SCHEMES,FILTER],fstar_hz=args.hz,clips=len(rows),new_clips=len(added),old_clips=160,
                verified_unchanged_payloads=sum(i["mdat_equal"] for i in rows),unique_streams=200,
                min_margin_px=min(r["margin_px"] for r in rows),max_new_luma_mae=max(v["foreground_luma_mae"] for v in added),
                new_frames=sum(r["frames"] for r in added),clip_bytes=sum(r["bytes"] for r in rows),
                ratings=0,all_decoded=True,existing_x5_archive_unchanged=True,
                start=started,end=stamp(),elapsed_s=elapsed,render_and_verify_s=ready-start,
                plan_sha256=sha(PRIVATE/"plan.json"),key_sha256=sha(PRIVATE/"mapping.csv"),
                receipts_sha256=sha(PRIVATE/"receipts.json"))
    dump(OUT/"package.json",packed)
    dump(OUT/"result.json",result)
    print(json.dumps(dict(result=result,package=packed),indent=2))


if __name__=="__main__":
    main()
