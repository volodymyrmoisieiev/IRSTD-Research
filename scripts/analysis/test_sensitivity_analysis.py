"""Reaggregate frozen IRDST counts. No model code or image access."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
import gzip
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "results/final_test/sensitivity_analysis"
LABELS = dict(zip(
    "unet-e12 dnanet-e10 dnanet-e12 segformer_imagenet-e12 yolo_scratch-e11 yolo_scratch-e12 yolo_coco-e08 yolo_coco-e12".split(),
    ["U-Net E12", "DNANet E10", "DNANet E12", "SegFormer-B0 E12",
     "YOLO Scratch E11", "YOLO Scratch E12", "YOLO COCO E8", "YOLO COCO E12"], strict=True))
VIEWS = ["Official Test", "Official Test − 28", "Clean Test", "Clean Test − 28"]
EXPECTED = [(8130,8341), (8102,8313), (7954,8165), (7926,8137)]
# Independent reference from the preliminary audit, in LABELS order.
REMOVED = [(28,2,0),(28,4,0),(28,3,0),(28,4,0),(25,2,3),(24,2,4),(28,4,0),(25,2,3)]
REFERENCE = [(8208,417,133),(8042,619,299),(7843,484,498),(8143,278,198),
             (7220,371,1121),(7141,377,1200),(7698,501,643),(7309,377,1032)]
CLEAN = [(8032,411,133),(7871,609,294),(7674,477,491),(7968,275,197),
         (7060,357,1105),(6982,373,1183),(7530,495,635),(7148,373,1017)]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def recover(args, hashes):
    files = dict(splits=args.splits, similarity=args.similarity, roles=args.roles,
                 rules=args.rules, baseline=args.metrics, thresholds=args.points)
    for key, path in files.items():
        hashes[key] = digest(path.read_bytes())
    check(json.loads(args.rules.read_bytes())["strict_rule"] == [.99,.995], "strict rule")
    roles = {r["image_id"]:r["full_role"] for r in read_csv(args.roles)}
    records = {(r["original_split"],r["image_id"]):r for r in read_csv(args.splits)}
    check(len(records)==40653, "split IDs")
    components = Counter(r["audited_similarity_component"] for r in records.values())
    pixels = Counter(r["pixel_sha256"] for r in records.values())
    pairs = {}
    fields = ["ssim","pearson","background_ssim","background_pearson"]
    for r in read_csv(args.similarity):
        if r["cohort"] not in ("hash","id_gap") or r["original_split_a"]==r["original_split_b"]:
            continue
        ids = {r["original_split_"+i]:r["image_id_"+i] for i in "ab"}
        x,y = ids["train"],ids["test"]
        if (x,y) in pairs:
            continue
        scores = [float(r[k] or "nan") for k in fields]
        strict = scores[0]>=.99 and scores[1]>=.995
        check(strict==(r["strict_similarity"]=="True"), "strict flag")
        if not (strict and scores[2]>=.99 and scores[3]>=.995):
            continue
        a,b = records["train",x],records["test",y]
        role = a["development_split"]
        if not role:
            continue
        comp = a["audited_similarity_component"]
        check(comp and comp==b["audited_similarity_component"] and components[comp]==2, "component")
        check(r["exact_pixels"]=="False" and all(not t["exact_duplicate_group"] and
              pixels[t["pixel_sha256"]]==1 for t in (a,b)), "duplicate group")
        check(b["clean_test"]==b["official_test"]=="True", "pair membership")
        pairs[x,y] = dict(train_id=x, development_split=role,
            full_role=roles[x] if role=="validation" else role, test_id=y,
            component=comp, cohort=r["cohort"], dhash=r["dhash_distance"],
            phash=r["phash_distance"], **{k:r[k] for k in fields})
    check(Counter(p["full_role"] for p in pairs.values())=={"train":26,"full_epoch_selection":2}, "roles")
    frames = {i:[r["clean_test"]=="True",int(r["target_count"])]
              for (split,i),r in records.items() if split=="test" and r["official_test"]=="True"}
    points = json.loads(args.points.read_bytes())
    baseline = [r for r in read_csv(args.metrics) if r["tolerance_px"]=="3" and float(r["fppi_cap"])==1]
    counts, thresholds = {}, {}
    for name in LABELS:
        h = thresholds[name] = points[name]["thresholds"]["1.00"]["threshold"]
        folder = args.checkpoints/name/"test"
        receipt = (folder/"COMPLETE.json").read_bytes()
        hashes[name+"/COMPLETE.json"] = digest(receipt)
        filename = "per_image.jsonl.gz"
        raw = (folder/filename).read_bytes()
        hashes[name+"/"+filename] = digest(raw)
        check(digest(raw)==json.loads(receipt)["payload"]["files"][filename]["sha256"], name)
        data = counts[name] = {}
        for line in gzip.decompress(raw).splitlines():
            r = json.loads(line)
            if r["threshold"]!=h or r["tolerance_px"]!=3:
                continue
            key = r["image_key"]
            i = key.removeprefix("test/")
            check(key=="test/"+i and i not in data and i in frames, "frame key")
            check(set(r["splits"])==({"official_test","clean_test"} if frames[i][0] else {"official_test"}), "membership")
            data[i] = [r[k] for k in ("tp","fp","fn")]
    return dict(frames=frames, pairs=[pairs[k] for k in sorted(pairs)], counts=counts,
                thresholds=thresholds, baseline=baseline, sources=hashes)


def aggregate(data, ids):
    t,p,n = map(sum,zip(*(data[i] for i in ids)))
    return dict(tp=t,fp=p,fn=n,object_precision=t/(t+p),pd=t/(t+n),
                object_f1=2*t/(2*t+p+n),fppi=p/len(ids))


def analyze(pack):
    frames = pack["frames"]
    excluded = {p["test_id"] for p in pack["pairs"]}
    check(len(pack["pairs"])==len(excluded)==len({p["train_id"] for p in pack["pairs"]})==28, "unique pairs")
    official = set(frames)
    clean = {i for i in frames if frames[i][0]}
    check(excluded<=clean and all(frames[i][1]==1 for i in excluded), "excluded targets")
    sets = [official,official-excluded,clean,clean-excluded]
    stats = [dict(subset=v, images=len(s), targets=sum(frames[i][1] for i in s)) for v,s in zip(VIEWS,sets)]
    check([(r["images"],r["targets"]) for r in stats]==EXPECTED, "subset sizes")
    metrics, deltas, removed, ranking = [],[],[],[]
    for j,name in enumerate(LABELS):
        data = pack["counts"][name]
        h = pack["thresholds"][name]
        check(data.keys()==official and all(t+n==frames[i][1] and min(t,p,n)>=0
              for i,(t,p,n) in data.items()), "coverage or target count")
        results = [aggregate(data,s) for s in sets]
        contribution = aggregate(data,excluded)
        for result,ref in [(results[0],REFERENCE[j]),(results[2],CLEAN[j]),(contribution,REMOVED[j])]:
            check(tuple(result[k] for k in ("tp","fp","fn"))==ref, "audit "+name)
        removed.append(dict(checkpoint=name,images=28,targets=28,**contribution))
        for i,result in enumerate(results):
            metrics.append(dict(checkpoint=name,threshold=h,fppi_cap=1.0,tolerance_px=3,**stats[i],**result))
            if i in (0,2):
                split = "official_test" if i==0 else "clean_test"
                row, = [r for r in pack["baseline"] if r["checkpoint"]==name and r["split"]==split]
                check(float(row["threshold"])==h and int(row["images"])==len(sets[i]) and
                      all(abs(float(row[k])-v)<1e-10 for k,v in result.items()), "baseline "+name)
        for a,b in [(0,1),(2,3),(0,2)]:
            diff = dict(checkpoint=name,before=VIEWS[a],after=VIEWS[b])
            for k in results[a]:
                pp = k in ("object_f1","pd","object_precision")
                col = k+("_pp" if pp else "")
                change = (results[b][k]-results[a][k])*(100 if pp else 1)
                diff["delta_"+col],diff["abs_"+col] = change,abs(change)
            deltas.append(diff)
    orders = []
    for view in VIEWS:
        ordered = sorted((r for r in metrics if r["subset"]==view),key=lambda r:-r["object_f1"])
        orders.append([r["checkpoint"] for r in ordered])
        ranking.extend(dict(subset=view,rank=i,checkpoint=r["checkpoint"],object_f1=r["object_f1"])
                       for i,r in enumerate(ordered,1))
    check(all(order==orders[0] for order in orders), "ranking changed")
    maxima = {v:max(r["abs_object_f1_pp"] for r in deltas if r["after"]==v) for v in VIEWS[1::2]}
    check(max(maxima.values())<.014, "F1 bound")
    return dict(subset_statistics=stats,subset_metrics=metrics,metric_deltas=deltas,
                excluded_frames_metrics=removed,ranking=ranking), maxima

def plots(out, tables):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"svg.hashsalt":"irdst","font.size":11,"text.color":"#182e43"})
    colors = ["#20547a","#aa501d"]
    def save(fig, stem):
        for ext in ("svg","png"):
            fig.savefig(out/(stem+"."+ext),dpi=300,facecolor="white",metadata={"Date":None} if ext=="svg" else {})
        plt.close(fig)
    fig,ax = plt.subplots(figsize=(10,4.7))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    ax.text(.5,.92,"Склад тестових підмножин IRDST",ha="center",size=16,weight="bold")
    for i,r in enumerate(tables["subset_statistics"]):
        x,y = [.23,.77][i%2],[.69,.23][i//2]
        ax.add_patch(plt.Rectangle((x-.18,y-.135),.36,.27,fc="#f5f8fa",ec=colors[i//2],lw=1.5))
        ax.text(x,y+.055,r["subset"],ha="center",weight="bold",size=13,color=colors[i//2])
        ax.text(x,y-.06,f'{r["images"]} {"кадри" if i==1 else "кадрів"} · {r["targets"]} {"ціль" if i==0 else "цілей"}',ha="center")
    for y in [.69,.23]:
        ax.annotate("",(.585,y),(.415,y),arrowprops=dict(arrowstyle="->"))
        ax.text(.5,y+.03,"−28 схожих",ha="center")
    for x in [.23,.77]:
        ax.annotate("",(x,.37),(x,.55),arrowprops=dict(arrowstyle="->"))
        ax.text(x+.015,.46,"−176 під час очищення",va="center",fontsize=10)
    save(fig,"subset_structure")
    fig,ax = plt.subplots(figsize=(11,6.6))
    fig.subplots_adjust(left=.23,right=.97,top=.84,bottom=.14)
    fig.suptitle("Зміна F1 після вилучення 28 схожих кадрів",size=16,weight="bold",y=.975)
    for j,v in enumerate(VIEWS[1::2]):
        vals = [r["delta_object_f1_pp"] for r in tables["metric_deltas"] if r["after"]==v]
        bars = ax.barh([i+(j-.5)*.37 for i in range(8)],vals,.31,color=colors[j],label=VIEWS[2*j])
        ax.bar_label(bars,labels=[f"{x:+.5f}".replace(".",",") for x in vals],padding=5,fontsize=10)
    ax.set_yticks(range(8),LABELS.values())
    ax.set_ylim(7.55,-.55)
    ax.set_xlim(-.03,.03)
    ax.xaxis.set_major_formatter(lambda x,pos:f"{x:.2f}".replace(".",","))
    ax.axvline(0,color="#24394b",lw=1)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#dce3ea")
    ax.spines[:].set_visible(False)
    ax.set_xlabel("ΔF1, відсоткові пункти (після вилучення мінус до вилучення)",labelpad=10)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2,frameon=False)
    save(fig,"f1_deltas")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-dir",type=Path)
    for key,path in dict(splits="data/processed/irdst_real_splits.csv",
            roles="data/processed/irdst_joint_confirmation_roles_s20261129_v1.csv",
            similarity="outputs/data_leakage/verified_similarity_metrics.csv",
            rules="outputs/data_leakage/summary.json",out="results/final_test/sensitivity_analysis",
            local="outputs/test_sensitivity_analysis").items():
        parser.add_argument("--"+key,type=Path,default=ROOT/path)
    for key in ("metrics","points","checkpoints","bundle"):
        parser.add_argument("--"+key,type=Path)
    args = parser.parse_args()
    out,local = args.out.resolve(),args.local.resolve()
    check(not local.is_relative_to(out) and not out.is_relative_to(local), "separate output directories")
    if args.bundle:
        with zipfile.ZipFile(args.bundle) as z:
            pack = json.loads(z.read("counts.json"))
    else:
        if not args.final_dir and not (args.metrics and args.points and args.checkpoints):
            args.final_dir, = (p.parent for p in (ROOT/"outputs/final_test").glob("*/full_test_metrics.csv"))
        args.metrics = args.metrics or args.final_dir/"full_test_metrics.csv"
        args.points = args.points or args.final_dir/"frozen_operating_points.json"
        args.checkpoints = args.checkpoints or args.final_dir/"checkpoints"
        pack = recover(args,{})
    tables,maxima = analyze(pack)
    out.mkdir(parents=True,exist_ok=True)
    local.mkdir(parents=True,exist_ok=True)
    bundle = args.bundle or local/"replay.zip"
    if not args.bundle:
        with zipfile.ZipFile(bundle,"w") as z:
            z.writestr(zipfile.ZipInfo("counts.json"),json.dumps(pack,separators=(",",":")),zipfile.ZIP_DEFLATED)
    private = {"pairs.csv":csv_bytes(pack["pairs"]),
               "excluded_test_ids.txt":("".join(i+"\n" for i in sorted(p["test_id"] for p in pack["pairs"]))).encode()}
    for file,data in private.items():
        (local/file).write_bytes(data)
    outputs = {k+".csv":csv_bytes(v) for k,v in tables.items()}
    outputs["sensitivity_metrics.json"] = encode(tables)
    for doc in ("README.md","scene_mapping_audit.md"):
        if out!=PUBLIC.resolve() and (PUBLIC/doc).exists():
            outputs[doc]=(PUBLIC/doc).read_bytes()
    for file,data in outputs.items():
        (out/file).write_bytes(data)
    plots(out,tables)
    checks = dict(mode="replay" if args.bundle else "source",fppi_cap=1.0,tolerance_px=3,
        thresholds=pack["thresholds"],source_sha256=pack["sources"],script_sha256=digest(Path(__file__).read_bytes()),
        bundle_sha256=digest(bundle.read_bytes()),local_sha256={k:digest(v) for k,v in private.items()},
        result_sha256={p.name:digest(p.read_bytes()) for p in sorted(out.iterdir())
                       if p.name in outputs or p.name in ("README.md","scene_mapping_audit.md",
                       "subset_structure.png","subset_structure.svg","f1_deltas.png","f1_deltas.svg")},
        verified=dict(source_selection_and_receipts=not bool(args.bundle),strict_floors=[.99,.995],
        unique_excluded=28,excluded_targets=28,baseline_rows=16,baseline_atol=1e-10,
        audit_counts_match=True,ranking_stable=True,max_abs_f1_pp=maxima,subset_sizes_match=True))
    (out/"verification.json").write_bytes(encode(checks))
    print("OK",json.dumps(maxima))


if __name__=="__main__":
    main()

