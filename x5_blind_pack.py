"""Create the offline rating package. Exclude every method label and private key file."""
from datetime import datetime
import html
import json
from pathlib import Path
import re
import sys
import time
import zipfile

from x5_blind import CLIPS, DELIVERY, OUT, VAULT, dump, mf, read, require, sha, stamp

import openpyxl as xl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.page import PageMargins
from openpyxl.utils import get_column_letter

HEADERS = ["抖动", "滑脚", "自然度", "与文字相符"]
GUIDE = [
    ("抖动", "频繁且剧烈", "几乎没有"),
    ("滑脚", "明显持续滑动", "几乎没有"),
    ("自然度", "很不自然", "很自然"),
    ("与文字相符", "完全不符", "完全相符"),
]

HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src 'self' file: blob:">
<title>动作观察 · 个人评分表</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#152f45;font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;font-size:15px}main{max-width:1240px;margin:0 auto;padding:clamp(14px,3vw,40px)}
header,.row,nav{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{font-size:25px;margin:0;letter-spacing:.03em}button,.import,select{font:inherit;cursor:pointer;border:1px solid #bccbd4;border-radius:8px;background:white;color:#16384e;padding:10px 15px}
button:focus-visible,.import:focus-within,select:focus-visible{outline:3px solid #2b8096;outline-offset:3px}
button:hover,.import:hover{background:#e2eff2}button.primary{background:#006e75;color:#fff;border-color:transparent}button.primary:hover{background:#005c65}
button:disabled{cursor:default;opacity:.42}
progress{width:100%;height:6px;border:none;appearance:none;accent-color:#007e84;margin:20px 0 2px}progress::-webkit-progress-bar{background:#dbe5e9;border-radius:4px}progress::-webkit-progress-value{background:#00828b;border-radius:4px}
article{border-radius:16px;overflow:hidden;border:1px solid #d6dfe4;background:white}section{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(325px,1fr);gap:22px;margin-top:20px;align-items:start}
video{display:block;width:100%;aspect-ratio:1.4;background:#e8eef3}#caption{font-family:Georgia,serif;font-size:clamp(18px,1.6vw,23px);line-height:1.42;color:#152f45;margin:8px 0 0;overflow-wrap:anywhere}
.pad{padding:22px}.minor,.key,#status,footer{color:#496374;font-size:13px;line-height:1.65}.key{font-family:Consolas,monospace;letter-spacing:.04em}
h2{font-size:18px;margin:0 0 4px}fieldset{border:0;min-width:0;margin:19px 0 0;padding:0}legend{font-size:15px;font-weight:bold;padding:0;margin-bottom:8px}
.picks{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px}.picks button{min-height:42px;padding:5px 0;font:600 17px system-ui}.picks [aria-pressed=true]{background:#006e75;color:white;border-color:#006e75}
.hints{display:flex;justify-content:space-between;gap:6px;margin-top:5px;font-size:12px;color:#516d7c}
nav{padding-top:20px;margin-top:20px;border-top:1px solid #d9e4e8}footer{margin-top:18px}#status{min-height:1.6em}
input[type=file]{position:absolute;opacity:0;pointer-events:none;width:1px;height:1px}
@media(max-width:790px){section{grid-template-columns:1fr;gap:12px}.pad{padding:16px}header h1{font-size:21px}button,.import,select{padding:9px 12px}.row{gap:8px}fieldset{margin-top:14px}}
</style>
</head>
<body>
<main>
<header><h1>动作观察 <span class="minor">个人评分表</span></h1>
<div class="row"><label class="import">导入进度<input id="file" type="file" accept=".csv"></label>
<button id="export" class="primary">导出评分 CSV</button></div></header>
<progress id="bar" value="0"></progress>
<div class="row"><span id="count" class="minor"></span><span id="status" role="status">离开前请导出评分，稍后可以导入继续。</span></div>
<section>
<article>
<video id="film" controls playsinline preload="auto" muted></video>
<div class="pad">
<div class="row"><label>片段 <select id="jump" aria-label="选择片段"></select></label><span id="code" class="key"></span></div>
<p id="caption" lang="en"></p>
<p class="minor">青色是人物左侧，橙色是右侧。先按原速完整播放，再对照文字评分。可按需重播。</p>
<div class="row"><button id="replay">从头播放</button><button id="todo">下一条未完成</button></div>
</div></article>
<article class="pad">
<h2>请独立评价此片段</h2>
<div class="minor">各项均为分数越高表现越好。2、3、4 分表示介于两端之间。再次点选同一分数可清空。</div>
<div id="questions"></div>
<nav><button id="prev">上一条</button><span id="left" class="minor"></span><button id="next" class="primary">下一条</button></nav>
</article>
</section>
<footer>记录只保存在当前页面内存中。关闭或刷新前请导出 CSV。导入时请选择本评分表导出的原文件。如需休息，可分多次完成。若视频无法加载，请先完整解压，再打开本页，或改用同目录的电子表格。</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const by=id=>document.getElementById(id);
const {clips,guide}=JSON.parse(by("data").textContent);
const size=clips.length, film=by("film");
let scores=clips.map(()=>Array(4).fill("")),pos=0,dirty=false;
const cols=["片段文件",...guide.map(item=>item[0])].join(",");
const complete=row=>row.every(Boolean);
const groups=guide.map(([label,low,high],i)=>{
 const field=document.createElement("fieldset"),title=document.createElement("legend");
 title.textContent=label;field.append(title);
 const picks=document.createElement("div");picks.className="picks";
 for(let n=1;n<=5;n++){
  const b=document.createElement("button");b.textContent=n;b.setAttribute("aria-label",label+" "+n+" 分");
  b.onclick=()=>{scores[pos][i]=scores[pos][i]===n?"":n;dirty=true;by("status").textContent="当前更改尚未导出。";refresh()};
  picks.append(b);
 }
 const hints=document.createElement("div");hints.className="hints";
 [low,high].forEach(v=>{let span=document.createElement("span");span.textContent=v;hints.append(span)});
 field.append(picks,hints);by("questions").append(field);return picks;
});
by("bar").max=size;
clips.forEach((item,i)=>by("jump").add(new Option(String(i+1),String(i))));
function refresh(){
 const done=scores.filter(complete).length;
 by("count").textContent="已完成 "+done+" / "+size+" 条";
 by("bar").value=done;
 by("left").textContent="已填 "+scores[pos].filter(Boolean).length+" / 4 项";
 by("todo").disabled=done===size;
 by("prev").disabled=pos===0;by("next").disabled=pos===size-1;
 groups.forEach((group,i)=>[...group.children].forEach((b,k)=>b.setAttribute("aria-pressed",String(scores[pos][i]===k+1))));
 [...by("jump").options].forEach((o,i)=>o.text=String(i+1)+" / "+size+(complete(scores[i])?" ✓":""));
}
function go(n){
 pos=n;const [name,caption]=clips[pos];film.pause();film.src="clips/"+name;film.load();
 by("code").textContent=name;by("caption").textContent=caption;by("jump").value=n;refresh();
}
by("prev").onclick=()=>go(pos-1);by("next").onclick=()=>go(pos+1);
by("jump").onchange=()=>go(Number(by("jump").value));
by("todo").onclick=()=>{for(let i=1;i<=size;i++){let j=(i+pos)%size;if(!complete(scores[j])){go(j);break}}};
by("replay").onclick=()=>{film.currentTime=0;film.play().catch(()=>by("status").textContent="视频未能加载，请确认已完整解压。")};
by("export").onclick=()=>{
 const rows=[cols,...clips.map(([name],i)=>[name,...scores[i]].join(","))];
 const blob=new Blob(["\uFEFF"+rows.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"});
 const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="ratings-"+Date.now()+".csv";
 document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
 by("status").textContent="请确认下载已保存，再关闭页面。";dirty=false;
};
by("file").onchange=async e=>{
 const file=e.target.files[0];e.target.value="";if(!file)return;
 try{
  const rows=(await file.text()).replace(/^\uFEFF/,"").trim().split(/\r?\n/);
  if(rows.shift()!==cols||rows.length!==size)throw Error();
  const loaded=rows.map((r,i)=>{
   const [name,...s]=r.split(",");
   if(name!==clips[i][0]||s.length!==4||s.some(x=>!/^[1-5]?$/.test(x)))throw Error();
   return s.map(x=>x?Number(x):"");
  });
  if(dirty&&!confirm("导入会覆盖当前未导出的评分，确定继续吗？"))return;
  scores=loaded;dirty=false;const first=loaded.findIndex(x=>!complete(x));
  go(first<0?0:first);by("status").textContent="已读取上次导出的评分。";
 }catch{by("status").textContent="导入失败。请使用该评分表导出的原始 CSV。"}
};
window.addEventListener("beforeunload",e=>{if(dirty){e.preventDefault();e.returnValue=""}});
go(0);
</script>
</body>
</html>
'''


def workbook(path, clips):
    wb=xl.Workbook()
    sheet=wb.active
    sheet.title="个人评分"
    sheet.sheet_view.showGridLines=False
    sheet.freeze_panes="D6"
    sheet.sheet_view.zoomScale=85
    sheet.sheet_properties.pageSetUpPr.fitToPage=True
    sheet.page_setup.orientation="landscape"
    sheet.page_setup.fitToWidth=1
    sheet.page_setup.fitToHeight=0
    sheet.print_title_rows="1:5"
    sheet.page_margins=PageMargins(left=.3,right=.3,top=.5,bottom=.5,header=.2,footer=.2)
    for c,w in enumerate([7,25,74,11,11,12,17],1):
        sheet.column_dimensions[get_column_letter(c)].width=w
    for r,(txt,fg,bg,size,h) in enumerate([
      ("   动作观察    /    个人评分表", "FFFFFF","16384E",16,34),
      ("    点击文件名播放。青色是人物左侧，橙色是右侧。请在看完整段后，独立填写 4 个整数。","203F55","E3EEF3",11,25),
      ("    1 分表示抖动剧烈、滑脚明显、很不自然或与文字完全不符。5 分表示几乎无抖动、几乎无滑脚、很自然或与文字完全相符。","203F55","E3EEF3",11,25),
      ("    各项均为分数越高表现越好。2、3、4 分介于两端之间。无法判断时可以暂留空白。请保留文件名并另存自己的评分表。","203F55","E3EEF3",11,25)],1):
        sheet.merge_cells(start_row=r,start_column=1,end_row=r,end_column=7)
        cell=sheet.cell(r,1,txt)
        cell.fill=PatternFill("solid",fgColor=bg)
        cell.font=Font(name="Microsoft YaHei",size=size,bold=r==1,color=fg)
        cell.alignment=Alignment(vertical="center")
        sheet.row_dimensions[r].height=h
    for c,txt in enumerate(["序号","片段文件","原始文字描述",*HEADERS],1):
        cell=sheet.cell(5,c,txt)
        cell.fill=PatternFill("solid",fgColor="006E75")
        cell.font=Font(name="Microsoft YaHei",bold=True,color="FFFFFF",size=11)
        cell.alignment=Alignment(horizontal="center",vertical="center")
    sheet.row_dimensions[5].height=30
    for i,(name,prompt) in enumerate(clips,1):
        r=i+5
        sheet.row_dimensions[r].height=max(34,18*((len(prompt)+62)//63))
        for c,v in enumerate([i,name,prompt,None,None,None,None],1):
            cell=sheet.cell(r,c,v)
            cell.fill=PatternFill("solid",fgColor=(("FFFFFF","F1F5F7") if c<=3 else ("E6F6F3","DDF0EE"))[i%2])
            if c==2:
                cell.hyperlink="clips/"+name
            if c==3:
                cell.data_type="s"
            cell.font=Font(name="Calibri",size=12 if c!=2 else 11,bold=c>3,underline="single" if c==2 else None,
                           color="007083" if c==2 else "16384E")
            cell.alignment=Alignment(horizontal="left" if c==3 else "center",vertical="center",wrap_text=c==3)
    validation=DataValidation(type="list",formula1='"1,2,3,4,5"',allow_blank=True)
    validation.showErrorMessage=True
    validation.errorTitle="评分范围"
    validation.error="请填入 1 至 5 的整数或保留空白。"
    validation.errorStyle="stop"
    sheet.add_data_validation(validation)
    validation.add(f"D6:G{len(clips)+5}")
    wb.save(path)
    wb.close()
    wb=xl.load_workbook(path)
    s=wb.active
    require((s.max_row,s.max_column)==(len(clips)+5,7),"Sheet dimensions changed")
    for r,(name,cap) in enumerate(clips,6):
        require(s.cell(r,2).hyperlink.target=="clips/"+name and s.cell(r,3).value==cap,"Clip link mismatch")
        require(all(s.cell(r,i).value is None for i in range(4,8)), "Rating leaked")
        require(all(s.cell(r,i).data_type!="f" for i in range(1,8)), "Unexpected formula")
    wb.close()


def main():
    start=time.monotonic()
    mf.limit_process()
    p=read(VAULT/"plan.json")
    result=read(OUT/"result.json")
    info=read(VAULT/"render_receipts.json")
    require(sha(VAULT/"plan.json")==result["plan_sha256"] and sha(VAULT/"render_receipts.json")==result["clip_hashes_sha256"],
            "Receipt mismatch")
    records={v["index"]:v for v in p["records"]}
    clips=[(j["code"]+".mp4", records[j["index"]]["caption"]) for j in p["jobs"]]
    require(len(clips)==len({c for c,_ in clips})==160,"Unexpected clip count")
    require(all(re.fullmatch("[A-F0-9]{12}\\.mp4",c) for c,_ in clips),"Unexpected filename")
    for c,_ in clips:
        require(info[c[:-4]]["sha256"]==sha(CLIPS/c),"File checksum mismatch")
    payload=json.dumps(dict(clips=clips,guide=GUIDE),ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    (DELIVERY/"index.html").write_text(HTML.replace("__DATA__",payload),encoding="utf8")
    workbook(DELIVERY/"ratings.xlsx",clips)
    (DELIVERY/"README.txt").write_text(
        "动作观察 · 个人评分说明\n\n"
        "请先完整解压，保留 clips 文件夹和文件名。每位评审使用独立的空白副本，选择一种方式即可。\n\n"
        "1. 用电脑浏览器打开 index.html。在页面内观看和评分。离开前点击“导出评分 CSV”，确认文件已保存。下次在同一个页面导入该 CSV 即可继续。请勿用表格软件改写后再导入。\n"
        "2. 或用 ratings.xlsx 填写并另存自己的一份副本。点击文件名播放，若无法跳转可直接在 clips 文件夹中找到同名视频。\n\n"
        "按给出的顺序逐条观察。每段先按原速看完整，再独立打分。可按需重播，也可分几次完成。播放末尾不要把重新开始当作抖动。"
        "青色表示人物左侧，橙色表示人物右侧。请根据动作本身判断，不与其他评审商议。文字使用原始英文描述。\n\n"
        "每项填写 1 至 5 的整数。分数越高表示表现越好。2、3、4 分介于两端之间。无法判断时可以暂留空白。\n"+
        "\n".join(name+"    1 分为"+low+"，5 分为"+high+"。" for name,low,high in GUIDE)+
        "\n\n请将自己的评分文件按组织者约定交回。两个评分文件相互独立，无需重复填写。页面不会上传任何内容。\n",
        encoding="utf-8-sig")
    allowed=["index.html","ratings.xlsx","README.txt"]+sorted("clips/"+c for c,_ in clips)
    archive=OUT/"review.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_STORED) as z:
        for fname in allowed:
            # Do not leak modification times or original folders through the ZIP metadata.
            header=zipfile.ZipInfo(fname, (2026,12,12,0,0,0))
            z.writestr(header,(DELIVERY/fname).read_bytes())
    with zipfile.ZipFile(archive) as z:
        require(z.namelist()==allowed and z.testzip() is None, "Incomplete ZIP or extra file")
        require(all(("private" not in n and "mapping" not in n and ".." not in n) for n in z.namelist()),
                "Private material exposed")
    digest=dict(filename=archive.name, bytes=archive.stat().st_size, sha256=sha(archive), files=len(allowed),
                package_complete=stamp(),pack_s=time.monotonic()-start,
                total_elapsed_s=(datetime.now().astimezone()-datetime.fromisoformat(result["start"])).total_seconds(),
                package_code_sha256=sha(Path(__file__)), packaging=[sys.executable,*sys.argv], openpyxl=xl.__version__,
                blanks=640,score_range=[1,5],high="less jitter, less skating, more natural, closer to caption",
                assessment="No human ratings collected. No subjective claim.")
    dump(OUT/"package.json",digest)
    print(digest)


if __name__=="__main__":
    main()
