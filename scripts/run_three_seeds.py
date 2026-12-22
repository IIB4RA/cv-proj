"""Run locked Stage 3/4 models on the same local manifest images."""
import argparse, hashlib, json, os, platform, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from seed_protocol import SEEDS, CONFIGS, TIMING_PROTOCOL, metrics_for_image, summarize, capped_sample

def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)

def guard(path, config):
    path.mkdir(parents=True, exist_ok=True)
    file = path / "run_config.json"
    if file.exists():
        if json.loads(file.read_text()) != config:
            raise ValueError(f"Configuration changed: {path}. Use a new output root.")
    elif any(path.iterdir()):
        raise ValueError(f"Refusing to reuse untracked output: {path}")
    else:
        write_json(file, config)

def fingerprint():
    import importlib.metadata as md
    files = [ROOT / "data" / n for n in ("manifest.csv","class_mapping.json","category_pixel_statistics.csv","seed_data_revision.json")]
    files += [ROOT / "src" / n for n in ("manifest.py","preprocess.py","random_forest.py","slic_rf.py","kmeans_seeded.py","kmeans_predict.py","prior_correction.py","seed_protocol.py")]
    files.append(Path(__file__))
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode()+f.read_bytes())
    versions = {n: md.version(n) for n in ("numpy","pandas","scikit-learn","scikit-image","joblib")}
    import cv2
    versions["opencv"] = cv2.__version__
    return {"fingerprint": h.hexdigest(), "versions": versions,
            "data": json.loads(files[3].read_text())}

def save_model(path, bundle):
    import joblib
    temp = path.with_suffix(".tmp")
    joblib.dump(bundle,temp,compress=3)
    temp.replace(path)

def sample_train(method, seed, rows, folder, identity, seed_root):
    from preprocess import load_sample
    from random_forest import extract_features, sample_pixels
    from slic_rf import create_superpixels, extract_region_features, get_region_labels
    from kmeans_seeded import sample_balanced
    from tqdm.auto import tqdm
    # Raw SLIC region descriptors are deterministic, independent of the training seed.
    if method == "slic_rf":
        cache = seed_root / "_shared_slic_regions"
        guard(cache, {"identity":identity,"config":CONFIGS[method],"kind":"deterministic_regions"})
    else:
        cache = folder / "sample_blocks"
        cache.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for start in tqdm(range(0,len(rows),20),desc=f"{method} training samples"):
        target = cache / f"{start:05d}.npz"
        if target.exists():
            with np.load(target,allow_pickle=False) as z:
                x,y = z["X"],z["y"]
                if method == "kmeans":
                    rng.bit_generator.state = json.loads(str(z["rng_state"].item()))
        else:
            bx,by = [],[]
            for i in range(start,min(start+20,len(rows))):
                image, mask = load_sample(rows.iloc[i])
                if method == "random_forest":
                    x,y = sample_pixels(extract_features(image,1),mask,seed+i)
                elif method == "kmeans":
                    x,y = sample_balanced(image,mask,rng)
                else:
                    seg = create_superpixels(image,1000,20)
                    x = extract_region_features(image,seg,1,True)
                    y = get_region_labels(seg,mask)
                    x,y = x[y!=255],y[y!=255]
                bx.append(x); by.append(y)
            x,y = np.concatenate(bx),np.concatenate(by)
            tmp = target.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,X=x,y=y,rng_state=json.dumps(rng.bit_generator.state))
            tmp.replace(target)
        xs.append(x); ys.append(y)
    X,y = np.concatenate(xs),np.concatenate(ys)
    if method != "kmeans":
        X,y = capped_sample(X,y,seed)
    return X,y

def get_model(method, seed, folder, rows, identity, root):
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from kmeans_seeded import fit_kmeans
    from manifest import CATEGORIES
    path = folder / "model.joblib"
    if path.is_file():
        bundle = joblib.load(path) # only our own run cache
        if bundle["seed"] != seed or bundle["method"] != method:
            raise ValueError("Wrong cached model")
        return bundle
    X,y = sample_train(method,seed,rows,folder,identity,root)
    counts = np.bincount(y.astype(int),minlength=5)
    if not np.all(counts>0):
        raise ValueError("Missing training class")
    if method == "kmeans":
        model = fit_kmeans(X,y,seed)
    else:
        c = CONFIGS[method]
        model = RandomForestClassifier(n_estimators=c["n_estimators"],max_depth=c["max_depth"],
                   class_weight=c.get("class_weight"),random_state=seed,n_jobs=-1)
        model.fit(X,y)
    bundle = dict(method=method,seed=seed,model=model,train_counts=counts.tolist())
    pd.DataFrame({"Category":CATEGORIES,"Samples":counts}).to_csv(folder/"training_samples.csv",index=False)
    save_model(path,bundle)
    return bundle

def evaluate(method, seed, folder, bundle, val, identity, device, run_label):
    import cv2
    from manifest import CATEGORIES, mask_to_categories
    from preprocess import load_image, load_mask, resize_image, resize_mask, preprocess
    from random_forest import predict_mask as pixel_predict
    from slic_rf import predict_mask as slic_predict
    from kmeans_seeded import predict_kmeans
    from prior_correction import prior_weights, predict_prior
    from tqdm.auto import tqdm
    model = bundle["model"]
    if method == "rf_prior":
        stats = pd.read_csv(ROOT/"data/category_pixel_statistics.csv").set_index("category").loc[CATEGORIES,"train"]
        weights = prior_weights(bundle["train_counts"],stats.to_numpy(),0.5)
    predictions = folder/"validation"; predictions.mkdir(exist_ok=True)
    # Always re-evaluate all images rather than combine timing across resumed sessions.
    result_path = folder/"results_validation.json"
    result_path.unlink(missing_ok=True)
    times,errors,records = [],[],[]
    cm = np.zeros((5,5),dtype=np.int64)
    for row in tqdm(val.itertuples(),total=len(val),desc=f"{method} seed {seed} validation"):
        start = time.perf_counter()
        image = preprocess(resize_image(load_image(ROOT/row.image_path)))
        if method == "random_forest": pred = pixel_predict(model,image)
        elif method == "slic_rf": pred = slic_predict(model,image,1000,20,1,True)
        elif method == "kmeans": pred = predict_kmeans(model,image)
        else: pred = predict_prior(model,image,weights)
        elapsed = time.perf_counter()-start
        ref = mask_to_categories(resize_mask(load_mask(ROOT/row.mask_path)))
        c,e = metrics_for_image(ref,pred)
        cm += c; errors.append(e); times.append(elapsed)
        records.append({"image_id":row.image_id,"seconds":elapsed,"healthy_coverage_error_pp":e})
        if not cv2.imwrite(str(predictions/f"{row.image_id}.png"),pred):
            raise IOError("Could not write prediction")
    summary,iou,dice = summarize(cm,errors,times)
    pd.DataFrame({"Category":CATEGORIES,"IoU":iou,"Dice":dice}).to_csv(folder/"scores_validation.csv",index=False)
    pd.DataFrame(records).to_csv(folder/"per_image.csv",index=False)
    np.save(folder/"confusion_validation.npy",cm)
    result = dict(method=method,seed=seed,config=CONFIGS[method],n_training_images=1790,
                  n_validation_images=len(val),split="validation",identity=identity,device=device,
                  run_label=run_label,timing_protocol=TIMING_PROTOCOL,**summary)
    if method=="rf_prior":
        result["prior_weights"] = weights.tolist()
        result["rf_train_counts"] = bundle["train_counts"]
    write_json(result_path,result)
    print(method,seed,summary)

def main():
    from manifest import load_manifest
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"outputs"/"three_seeds")
    parser.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    parser.add_argument("--methods",nargs="+",choices=list(CONFIGS),default=list(CONFIGS))
    parser.add_argument("--run-label",required=True,help="Identify one comparable CPU/runtime environment; change for different machines")
    args = parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds) or not set(args.seeds)<=set(SEEDS):
        parser.error(f"Choose unique seeds from {SEEDS}")
    train,val = load_manifest("train"),load_manifest("validation")
    if len(train)!=1790 or len(val)!=170: raise ValueError("Unexpected fixed splits")
    for rows in (train,val):
        if rows.image_id.duplicated().any(): raise ValueError("Duplicate IDs")
        for row in rows.itertuples():
            if not (ROOT/row.image_path).is_file() or not (ROOT/row.mask_path).is_file():
                raise FileNotFoundError(f"Missing {row.image_id}. Run scripts/prepare_seed_data.py")
    identity=fingerprint()
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").is_file():
        cpu = next((l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")),cpu)
    device=dict(cpu=cpu,logical_cores=os.cpu_count(),platform=platform.system(),python=platform.python_version())
    root=args.output.resolve()
    if root in (ROOT,ROOT/"outputs") or any(root==ROOT/"outputs"/m for m in ("rf_repro","rf_prior","kmeans","slic_rf")):
        parser.error("Choose a new independent output directory.")
    root.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds:
        for method in args.methods:
            folder=root/method/f"seed_{seed}"
            guard(folder,dict(method=method,seed=seed,identity=identity,config=CONFIGS[method]))
            base = "random_forest" if method=="rf_prior" else method
            basefolder=root/base/f"seed_{seed}"
            guard(basefolder,dict(method=base,seed=seed,identity=identity,config=CONFIGS[base]))
            bundle=get_model(base,seed,basefolder,train,identity,root)
            evaluate(method,seed,folder,bundle,val,identity,device,args.run_label)

if __name__=="__main__":
    main()
