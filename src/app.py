
"""Forest & Flood test GUI.  Run:  python app.py   then open http://127.0.0.1:8000"""
import base64, io, json, itertools
from pathlib import Path

import joblib, numpy as np, pandas as pd, uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image
from scipy.ndimage import uniform_filter

BASE = Path(__file__).parent
MODELS = BASE / "models"

FLOOD_COLS = ['latitude', 'longitude', 'dw_built', 'dw_crops', 'dw_grass', 'dw_trees', 'dw_water',
              'elevation', 'hand', 'rain_14d', 'rain_1d', 'rain_30d', 'rain_3d', 'rain_7d',
              'rain_prev7d', 'runoff_7d_mm', 'slope', 'soil_moist_l1', 'soil_moist_l2',
              'upstream_area_km2', 'water_occurrence', 'year', 'month', 'day', 'day_of_year',
              'month_sin', 'month_cos']
FOREST_THRESHOLD = 0.36
TEX_BANDS, TEX_WINS, TEX_STATS = ["B4", "B5", "B6", "NDVI", "NDWI"], [5, 15], ["mean", "std"]

app = FastAPI()
state = {"errors": {}}

try:
    state["flood"] = joblib.load(MODELS / "flood" / "flood_model.pkl")
    state["scaler"] = joblib.load(MODELS / "flood" / "scaler.pkl")
except Exception as e:
    state["errors"]["flood"] = repr(e)
try:
    state["forest"] = joblib.load(MODELS / "forest" / "lgb_final.pkl")
except Exception as e:
    state["errors"]["forest"] = repr(e)


# ---------------------------------------------------------------- flood
def add_date_features(df):
    if "date" in df.columns:
        d = pd.to_datetime(df["date"], errors="coerce")
        derived = {"year": d.dt.year, "month": d.dt.month, "day": d.dt.day,
                   "day_of_year": d.dt.dayofyear,
                   "month_sin": np.sin(2 * np.pi * d.dt.month / 12),
                   "month_cos": np.cos(2 * np.pi * d.dt.month / 12)}
        for k, v in derived.items():
            if k not in df.columns:
                df[k] = v
    return df


@app.post("/api/flood/predict")
async def flood_predict(threshold: float = Form(0.5), rows_json: str = Form(None),
                        file: UploadFile = File(None)):
    if "flood" not in state:
        return JSONResponse({"error": "Flood model not loaded", "detail": state["errors"]}, 500)
    if file is not None and file.filename:
        df = pd.read_csv(io.BytesIO(await file.read()))
    elif rows_json:
        df = pd.DataFrame(json.loads(rows_json))
    else:
        return JSONResponse({"error": "Provide a CSV or manual row"}, 400)
    df = df.replace(["Missing", "NoData", "nodata", "missing", ""], np.nan)
    df = add_date_features(df)
    for c in FLOOD_COLS:
        if c not in df.columns:
            df[c] = np.nan
    X = df[FLOOD_COLS].apply(pd.to_numeric, errors="coerce")
    miss = X.isna()
    sc = state["scaler"]
    Xf = X.fillna(pd.Series(sc.mean_, index=FLOOD_COLS))  # missing -> training mean (neutral)
    prob = state["flood"].predict_proba(sc.transform(Xf))[:, 1]
    out = df.copy()
    out["flood_probability"] = prob.round(4)
    out["flood_prediction"] = (prob >= threshold).astype(int)
    out["missing_fields"] = miss.apply(lambda r: ", ".join(r.index[r]) or "-", axis=1)
    shown = out.head(50000).astype(object).where(out.head(50000).notna(), "Missing")
    return {"n": len(out), "flood_count": int(out["flood_prediction"].sum()),
            "mean_prob": float(prob.mean()), "rows_with_missing": int(miss.any(axis=1).sum()),
            "columns": list(shown.columns), "rows": shown.values.tolist()}


@app.get("/api/flood/template")
def flood_template():
    cols = ["region_id", "cell_id", "date"] + FLOOD_COLS[:21]
    return Response(",".join(cols) + "\n", media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=flood_template.csv"})


# ---------------------------------------------------------------- forest
def read_any(raw):
    """Try joblib, plain pickle (utf-8 / latin1 for py2 files), numpy, torch."""
    import pickle
    errs = []
    loaders = [
        ("joblib", lambda: joblib.load(io.BytesIO(raw))),
        ("pickle", lambda: pickle.loads(raw)),
        ("pickle-latin1", lambda: pickle.loads(raw, encoding="latin1")),
        ("pickle-bytes", lambda: pickle.loads(raw, encoding="bytes")),
        ("numpy", lambda: np.load(io.BytesIO(raw), allow_pickle=True)),
    ]
    try:
        import torch
        loaders.append(("torch", lambda: torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)))
    except ImportError:
        pass
    for name, fn in loaders:
        try:
            return fn()
        except Exception as e:
            errs.append(f"{name}: {type(e).__name__}")
    raise ValueError(f"Could not read file (first bytes: {raw[:12]!r}). Tried -> " + "; ".join(errs))


def load_patch(raw):
    obj = read_any(raw)
    if isinstance(obj, dict):  # py2 pickles may have bytes keys
        obj = {(k.decode() if isinstance(k, bytes) else k): v for k, v in obj.items()}
    mask = None
    if isinstance(obj, dict):
        arrs = {k: np.asarray(v) for k, v in obj.items() if hasattr(v, "shape") or isinstance(v, (list, np.ndarray))}
        img_k = max((k for k, v in arrs.items() if v.ndim == 3), key=lambda k: arrs[k].size, default=None)
        if img_k is None:
            raise ValueError(f"No 3-D image array in patch. Keys: {list(obj.keys())}")
        img = arrs[img_k]
        for k, v in arrs.items():
            if v.ndim == 2 and any(t in k.lower() for t in ("mask", "label", "gt", "target")):
                mask = v
    elif isinstance(obj, (tuple, list)):
        img = np.asarray(obj[0])
        mask = np.asarray(obj[1]) if len(obj) > 1 and np.ndim(obj[1]) == 2 else None
    else:
        img = np.asarray(obj)
    if img.ndim != 3:
        raise ValueError(f"Expected 3-D array, got shape {img.shape}")
    if img.shape[0] < img.shape[-1]:  # CHW -> HWC
        img = np.transpose(img, (1, 2, 0))
    if img.shape[-1] < 11:
        raise ValueError(f"Need >= 11 bands, got {img.shape[-1]}")
    return img[..., :11].astype("float32"), mask


def features(x):                       # identical to Round 2 training code
    e = 1e-6; b = lambda i: x[..., i]
    idx = [(b(4)-b(3))/(b(4)+b(3)+e), (b(2)-b(4))/(b(2)+b(4)+e),
           (b(4)-b(6))/(b(4)+b(6)+e), (b(5)-b(4))/(b(5)+b(4)+e)]   # NDVI, NDWI, NBR, NDBI
    return np.concatenate([x, np.stack(idx, -1)], -1)


def build_features(x):                 # 35 features, identical to Round 2 pix_features
    f = features(x); sel = f[..., [3, 4, 5, 11, 12]]; out = [f]   # B4, B5, B6, NDVI, NDWI
    for s in (5, 15):
        m = uniform_filter(sel, size=(s, s, 1)); m2 = uniform_filter(sel ** 2, size=(s, s, 1))
        out += [m, np.sqrt(np.maximum(m2 - m ** 2, 0))]
    return np.concatenate(out, -1)


def png64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr.astype("uint8")).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.post("/api/forest/predict")
async def forest_predict(file: UploadFile = File(...), threshold: float = Form(FOREST_THRESHOLD)):
    if "forest" not in state:
        return JSONResponse({"error": "Forest model not loaded", "detail": state["errors"]}, 500)
    try:
        img, gt = load_patch(await file.read())
    except Exception as e:
        return JSONResponse({"error": str(e)}, 400)
    H, W, _ = img.shape
    img = np.nan_to_num(img)
    nodata = (img == 0).all(-1)
    X = build_features(img).reshape(-1, 35)
    prob = np.zeros(H * W, dtype="float32")
    valid = ~nodata.ravel()
    prob[valid] = state["forest"].predict_proba(X[valid])[:, 1]
    mask = (prob.reshape(H, W) > threshold) & ~nodata

    rgb = img[..., [3, 2, 1]]
    lo, hi = np.percentile(rgb[~nodata], 2) if (~nodata).any() else 0, np.percentile(rgb[~nodata], 98) if (~nodata).any() else 1
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-9), 0, 1) * 255
    mask_img = np.zeros((H, W, 3)); mask_img[mask] = (34, 139, 34); mask_img[~mask & ~nodata] = (235, 235, 235)
    mask_img[nodata] = (90, 90, 90)
    overlay = rgb.copy(); overlay[mask] = 0.55 * overlay[mask] + 0.45 * np.array([0, 255, 0])

    nvalid = int((~nodata).sum())
    res = {"filename": file.filename, "district": file.filename.rsplit("_", 2)[0].replace("_", " ").title(),
           "size": [H, W], "valid_pixels": nvalid, "nodata_pixels": int(nodata.sum()),
           "forest_pixels": int(mask.sum()),
           "forest_pct": round(100 * mask.sum() / nvalid, 2) if nvalid else "NoData",
           "image": png64(rgb), "mask": png64(mask_img), "overlay": png64(overlay)}
    if gt is not None and gt.shape == (H, W):      # labels: 0 NoData, 1 Non-forest, 2 Forest
        ref_v = (gt > 0) & ~nodata
        rf, rn = (gt == 2) & ref_v, (gt == 1) & ref_v
        pf, pn = mask & ref_v, ~mask & ref_v
        iou = lambda r, p: float((r & p).sum() / max((r | p).sum(), 1))
        res["ref_forest_pct"] = round(100 * rf.sum() / max(ref_v.sum(), 1), 2)
        res["forest_iou"] = round(iou(rf, pf), 4)
        res["mIoU"] = round((iou(rf, pf) + iou(rn, pn)) / 2, 4)
        res["accuracy"] = round(float(((rf & pf) | (rn & pn)).sum() / max(ref_v.sum(), 1)), 4)
    return res


@app.get("/api/health")
def health():
    return {"flood_loaded": "flood" in state, "forest_loaded": "forest" in state,
            "errors": state["errors"], "flood_cols": FLOOD_COLS, "forest_threshold": FOREST_THRESHOLD}


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
