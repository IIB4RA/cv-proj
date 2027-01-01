"""Generate historical and new multi-seed comparisons (missing runs stay blank)."""
import argparse, csv, json, math, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from seed_protocol import SEEDS, CONFIGS, TIMING_PROTOCOL

METRICS = ("mIoU5","Mean_Dice","healthy_coverage_error_pp","healthy_within_5pp_percent","seconds_per_image")
BASELINES = ("random_forest","kmeans","rf_prior")

def read(path):
    return json.loads(path.read_text())

def write_csv(path, rows, fields):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def historical(out):
    methods={"random_forest":("Random Forest",42,"Random Forest"),
             "kmeans":("K-Means",0,"K-Means"),
             "rf_prior":("RF + Prior",42,"Random Forest + prior")}
    with (ROOT/"outputs/timing/laptop_inference_time.csv").open(newline="") as f:
        timing={r["method"]:float(r["mean_s_per_image"]) for r in csv.DictReader(f)}
    rows=[]
    for m,(name,seed,t) in methods.items():
        s=read(ROOT/f"outputs/evaluation/{m}/summary.json")
        c=read(ROOT/f"outputs/coverage/{m}/coverage_summary.json")
        rows.append(dict(method=name,seed=seed,mIoU5=s["mIoU_5"],Mean_Dice=s["mDice_5"],
           healthy_coverage_error_pp=c["Mean_Healthy_Coverage_Error_pp"],
           healthy_within_5pp_percent=c["Healthy_Coverage_Success_Rate_Percent"],
           seconds_per_image=timing[t],n_validation_images=s["n_images"],
           timing_note="Stage 3 laptop CPU, end-to-end, 20 images",
           source=f"outputs/evaluation/{m}/summary.json; outputs/coverage/{m}/coverage_summary.json; outputs/timing/laptop_inference_time.csv"))
    s=read(ROOT/"outputs/slic_rf/results_validation.json")
    rows.append(dict(method="SLIC + RF",seed=s["seed"],mIoU5=s["mIoU5"],Mean_Dice=s["Mean_Dice"],
         healthy_coverage_error_pp=s["healthy_coverage_error_pp"],healthy_within_5pp_percent="",
         seconds_per_image=s["seconds_per_image"],n_validation_images=s["n_validation_images"],
         timing_note="Stage 4 Colab, prediction only, NOT comparable with laptop timings",
         source="outputs/slic_rf/results_validation.json"))
    write_csv(out/"historical_comparison.csv",rows,["method","seed",*METRICS,"n_validation_images","timing_note","source"])
    return rows

def aggregate(root,out):
    rows=[]; completed={}; all_records=[]
    for m,c in CONFIGS.items():
        completed[m]=[]
        for seed in SEEDS:
            p=root/m/f"seed_{seed}"/"results_validation.json"
            row={"method":m,"seed":seed,"status":"missing",**{k:"" for k in METRICS},"source":""}
            if p.is_file():
                d=read(p)
                if (d.get("method")!=m or d.get("seed")!=seed or d.get("config")!=c or
                    d.get("split")!="validation" or d.get("n_validation_images")!=170 or
                    d.get("n_training_images")!=1790 or d.get("timing_protocol")!=TIMING_PROTOCOL):
                    raise ValueError(f"Result inconsistent with locked protocol: {p}")
                for k in METRICS:
                    v=d[k]
                    if not isinstance(v,(float,int)) or not math.isfinite(v) or v<0:
                        raise ValueError(f"Invalid metric {k}: {p}")
                    if k in ("mIoU5","Mean_Dice") and v>1: raise ValueError(f"Invalid metric {k}")
                    if k in ("healthy_coverage_error_pp","healthy_within_5pp_percent") and v>100: raise ValueError(f"Invalid metric {k}")
                    row[k]=v
                if not d.get("identity") or not d.get("device") or not d.get("run_label"):
                    raise ValueError(f"Missing provenance: {p}")
                row.update(status="complete",source=str(p))
                completed[m].append(d); all_records.append(d)
            rows.append(row)
    if all_records and any(x["identity"]!=all_records[0]["identity"] or x["total_valid_pixels"]!=all_records[0]["total_valid_pixels"] for x in all_records):
        raise ValueError("Mixed datasets/software fingerprints/valid pixel counts; do not combine.")
    timing_ok=not all_records or all((d["device"],d["run_label"])==(all_records[0]["device"],all_records[0]["run_label"]) for d in all_records)
    write_csv(out/"three_seed_results.csv",rows,["method","seed","status",*METRICS,"source"])
    summaries=[]; means={}
    for m,records in completed.items():
        r=dict(method=m,n_completed=len(records),n_required=3,status="complete" if len(records)==3 else "pending")
        for k in METRICS:
            r[k+"_mean"]=r[k+"_sd"]=r[k+"_mean_pm_sd"]=""
            if len(records)==3 and (k!="seconds_per_image" or timing_ok):
                v=[x[k] for x in records]
                mean,sd=statistics.mean(v),statistics.stdev(v)
                r[k+"_mean"],r[k+"_sd"],r[k+"_mean_pm_sd"]=mean,sd,f"{mean:.6f} ± {sd:.6f}"
        if len(records)==3: means[m]=r["mIoU5_mean"]
        summaries.append(r)
    fields=["method","n_completed","n_required","status"]+[k+s for k in METRICS for s in ("_mean","_sd","_mean_pm_sd")]
    write_csv(out/"comparison_baseline_vs_slic.csv",summaries,fields)
    best=max(BASELINES,key=lambda m:means[m]) if all(m in means for m in BASELINES) else None
    report=["# Three-seed validation", "", "All values in this table are NEW runs; historical results are in historical_comparison.csv.",
            "mIoU and Dice are fractions (0–1); coverage is percentage points; SD is sample SD (n−1).",
            "", "| Method | Completed | mIoU mean ± SD | Dice mean ± SD | Coverage error mean ± SD | Within 5 pp (%) mean ± SD | Seconds/image mean ± SD |",
            "|---|---:|---|---|---|---|---|"]
    for r in summaries:
        report.append("| "+ " | ".join([r["method"],f'{r["n_completed"]}/3']+[r[k+"_mean_pm_sd"] or "Pending / not comparable" for k in METRICS])+" |")
    report.extend(["",f"Best baseline by mean mIoU: {best or 'Pending all three baseline methods'}"])
    if best and "slic_rf" in means:
        report.append(f"SLIC minus best baseline: {(means['slic_rf']-means[best])*100:.3f} percentage points.")
    if not timing_ok:
        report.append("Timing aggregates suppressed: device or run label mismatch.")
    report.append("Deep-reference gap closure G cannot be established without the comparable DeepLabV3+ reference.")
    (out/"comparison_report.md").write_text("\n".join(report)+"\n")
    return summaries

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=ROOT/"outputs"/"three_seeds")
    p.add_argument("--output",type=Path,default=ROOT/"outputs"/"comparison")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    historical(a.output)
    aggregate(a.input,a.output)
    print("Wrote comparison tables to",a.output)

if __name__=="__main__":
    main()
