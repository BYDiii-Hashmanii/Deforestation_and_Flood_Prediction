# Deforestation and Flood Prediction

A local demonstration app for two environmental machine-learning inference workflows: estimating flood probability for tabular location/date measurements and classifying forest cover in multispectral satellite patches. It is intended for developers and reviewers exploring the bundled models and training experiments; predictions are not a substitute for an operational warning or validated land-cover product.

**Status:** The FastAPI inference app, a small browser interface, and serialized flood and forest model artifacts are present. Training notebooks document experiments but depend on datasets outside this repository. No automated test suite, deployment configuration, or application authentication is included.

## Quick start

### Requirements

- Python 3.10 is recorded in [`.python-version`](.python-version); [`pyproject.toml`](pyproject.toml) allows Python 3.10 or later.
- Git and a local Python virtual environment.
- Internet access for the initial `pip install` unless the required packages are already available from a local package cache. Once installed, the inference app uses the checked-in model files and does not request external data or services.

From the repository root, create an environment and install the app's runtime packages (the commands below are also recorded in the existing project setup documentation):

**Windows PowerShell**

```powershell
git clone https://github.com/BYDiii-Hashmanii/Deforestation_and_Flood_Prediction.git
cd Deforestation_and_Flood_Prediction
python -m venv .venv
.venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart joblib numpy pandas pillow scipy scikit-learn==1.6.1 lightgbm
.venv\Scripts\python.exe src/app.py
```

**macOS / Linux**

```sh
git clone https://github.com/BYDiii-Hashmanii/Deforestation_and_Flood_Prediction.git
cd Deforestation_and_Flood_Prediction
python3 -m venv .venv
.venv/bin/python -m pip install fastapi uvicorn python-multipart joblib numpy pandas pillow scipy scikit-learn==1.6.1 lightgbm
.venv/bin/python src/app.py
```

Open <http://127.0.0.1:8000/>. On first load, open the **Status** tab: both models should show as loaded. A direct health check is <http://127.0.0.1:8000/api/health>. The app binds to loopback (`127.0.0.1`), not to a public interface.

> `pyproject.toml` and `uv.lock` describe a different, broader dependency set (including Streamlit and geospatial / TensorFlow packages); the actual entry point is the FastAPI app above. The project metadata does not declare all packages imported by `src/app.py`, so installing only from `pyproject.toml` is not a verified substitute for the runtime command here.

## What the app does

The interface in [`src/static/index.html`](src/static/index.html) has three tabs:

- **Flood:** enter a single sample using the prefilled form or upload a CSV for batch scoring. Adjust the probability cutoff, run prediction, inspect row-level probability/class and missing-field information, and download the result CSV.
- **Forest:** upload a serialized satellite patch, set the classification cutoff, view the RGB preview, predicted forest mask and overlay, and download PNG images plus a statistics CSV.
- **Status:** check whether the saved flood and forest artifacts loaded during server startup and inspect any load errors.

These are inference flows only. The app does not download imagery, fetch rainfall or terrain measurements, save predictions to a database, retrain a model, or provide user accounts/roles. There is no seeded user data or role-based demo workflow.

## First-use walkthrough

1. Start the server from the repository root and confirm **Flood model: loaded** and **Forest model: loaded** on the Status tab.
2. In **Flood**, use the prefilled example and select **Run flood model**. The app returns one probability, a `0`/`1` classification, and a missing-fields list. The default cutoff is `0.50`; a probability equal to or above it is classified as flood. The example is illustrative, not a ground-truth case.
3. To score a file, use **Download template** or `GET /api/flood/template`, fill the feature columns, and select the CSV. If a CSV is selected, it takes precedence over the manual form. Results are shown in the page and can be downloaded as `flood_predictions.csv`.
4. In **Forest**, use a trusted patch in the format described below. Select **Run forest model** to get the visualization and summary. If the patch carries a 2-D label mask in the recognized tuple/dictionary form, matching-size labels also enable reference metrics.

The repository does not include a small, clearly designated demo input patch or flood sample CSV; the flood UI itself supplies its own example values. The bundled binary model files allow inference without the training datasets, but uploading a patch requires you to provide a compatible input.

## Workflows and model behavior

```mermaid
flowchart LR
    Browser[Browser dashboard] -->|manual row / CSV| Flood[FastAPI flood route]
    Browser -->|serialized multispectral patch| Forest[FastAPI forest route]
    Flood --> Clean[Date features and numeric coercion]
    Clean --> Impute[Fill missing values from scaler means]
    Impute --> Scale[Saved StandardScaler]
    Scale --> RF[Saved flood classifier]
    RF --> FloodResult[Probabilities, threshold classes, row report]
    Forest --> Decode[Deserialize and validate image array]
    Decode --> Features[11 bands + indices + neighborhood statistics]
    Features --> LGB[Saved LightGBM classifier]
    LGB --> ForestResult[Mask, preview, overlay, statistics]
```

### Flood scoring

The model takes 27 numeric features in the exact order declared in [`src/app.py`](src/app.py):

`latitude`, `longitude`, `dw_built`, `dw_crops`, `dw_grass`, `dw_trees`, `dw_water`, `elevation`, `hand`, `rain_14d`, `rain_1d`, `rain_30d`, `rain_3d`, `rain_7d`, `rain_prev7d`, `runoff_7d_mm`, `slope`, `soil_moist_l1`, `soil_moist_l2`, `upstream_area_km2`, `water_occurrence`, `year`, `month`, `day`, `day_of_year`, `month_sin`, `month_cos`.

For each row, the service parses an optional `date` and derives the six calendar fields only when each corresponding field is absent. It converts the model columns to numbers; absent columns, nonnumeric values, blank strings, and the recognized strings `Missing`, `NoData`, `nodata`, and `missing` become missing. Missing values are replaced with the corresponding saved scaler training mean, then transformed with the saved scaler before the classifier returns class-1 probability. A supplied threshold determines the label (`probability >= threshold`); it does not change the probability. The response includes row details and summary counts. When more than 50,000 rows are submitted, the `n` and aggregate count cover the full input but the returned/displayed row list is capped at 50,000.

The fallback can produce a prediction even when important inputs are absent; that output should not be read as evidence that those inputs were unimportant. The app reports missing columns/values per row but does not reject inputs based on completeness, validate physical ranges, or fetch real measurements. An invalid or unparseable date yields missing derived values unless explicit date features were provided.

### Forest-cover scoring

The app accepts a trusted serialized object containing an image array (or a dictionary with a 3-D image array). It handles HWC arrays and attempts CHW-to-HWC conversion, requires at least 11 channels, and ignores channels after the first 11. The training data described in the notebook uses `(256, 256, 11)` patches, bands `B1` through `B11`. The optional reference mask is expected to be 2-D with labels `0` = NoData, `1` = non-forest, and `2` = forest.

The implementation replaces non-finite pixel values with finite values, identifies NoData where all 11 bands equal zero, and computes 35 per-pixel features: the 11 bands, NDVI/NDWI/NBR/NDBI, and 5×5 and 15×15 means and standard deviations for B4, B5, B6, NDVI and NDWI. It uses the bundled LightGBM model and a default threshold of `0.36`; a valid pixel is forest only when its predicted probability is strictly greater than the threshold. NoData pixels remain outside the predicted forest mask. `forest_pct` is the predicted forest share of valid pixels; if all pixels are NoData it is returned as `"NoData"`. If the optional label mask has the same dimensions, the response additionally reports reference forest percentage, forest IoU, mean IoU and accuracy over non-NoData reference pixels.

Example of the cutoff rule using synthetic probabilities: with threshold `0.36`, a valid pixel scored `0.36` is not marked forest because this workflow uses `>`; one scored `0.37` is marked forest. This is only an illustration of the decision rule, not a model result.

### Errors and safety boundaries

- If a model file is missing, incompatible, or cannot be deserialized at startup, the app records a load error. Health reports model status; requests for that model return HTTP 500 with a model-not-loaded error.
- Flood prediction without a non-empty CSV file or JSON row input returns HTTP 400. Invalid CSV/JSON contents and later model/runtime exceptions are not comprehensively normalized by the service and may produce server errors.
- Forest file decoding/shape validation errors return HTTP 400. Forest inference errors after decoding are not caught by the route.
- **Do not expose this app to untrusted users or the public internet.** The forest endpoint deserializes uploaded data using joblib/pickle (and NumPy object loading); deserialization of an untrusted file can execute code. There is no authentication, authorization, upload-size limit, or rate limit. Only upload files you created or obtained from a trusted source, and keep the server local.

## HTTP interface

FastAPI's interactive API documentation is available at <http://127.0.0.1:8000/docs> while the app is running.

| Method and path | Input | Result / behavior |
| --- | --- | --- |
| `GET /` | None | Serves the browser dashboard. |
| `GET /api/health` | None | Model loaded flags, load errors, flood feature list and default forest threshold. |
| `GET /api/flood/template` | None | CSV header for a flood upload. |
| `POST /api/flood/predict` | Multipart `file` (CSV), or `rows_json` (JSON array encoded as text); optional `threshold` (default `0.5`). | JSON containing `n`, flood count, mean probability, rows-with-missing count, output columns and row values. CSV wins if both file and rows are supplied. |
| `POST /api/forest/predict` | Multipart serialized patch in required `file`; optional `threshold` (default `0.36`). | JSON with patch summary and PNG data URLs for RGB image, mask and overlay; label metrics if a compatible mask is included. |

Example request with a prepared CSV and server running:

```powershell
curl.exe -F "file=@measurements.csv" -F "threshold=0.5" http://127.0.0.1:8000/api/flood/predict
```

The endpoints are unauthenticated and perform no persistent writes. The browser and API are intended for local experimentation.

## Architecture and repository layout

This is a Python inference service with an inline HTML/CSS/JavaScript client. There is no database or separate frontend build step.

```text
.
├── main.py                         # generated starter greeting; not the web-app entry point
├── pyproject.toml                  # project metadata and broad dependency declaration
├── uv.lock                         # uv dependency lock
├── .python-version                 # Python 3.10
└── src/
    ├── app.py                      # FastAPI app, model loading, routes, preprocessing and output images
    ├── static/
    │   └── index.html               # dashboard and API client
    ├── models/
    │   ├── flood/
    │   │   ├── flood_model.pkl      # trained flood classifier
    │   │   └── scaler.pkl           # fitted feature scaler
    │   └── forest/
    │       ├── lgb_final.pkl        # trained forest LightGBM classifier
    │       ├── lgb_final_config.json # threshold and feature description
    │       ├── config.json          # U-Net experiment metadata; not the app's loaded model
    │       └── split.json           # training notebook split metadata
    └── model_training/
        ├── Flood_model_train/flood_pred.ipynb
        └── Forest_model_train/forest_det.ipynb
```

`src/app.py` loads the three runtime artifacts relative to its own directory when imported. The UI sends HTTP requests to that same process; inference results are returned in memory and rendered by the browser. The repository has no migrations, database initialization, seed command, CI workflow, or test directory. `main.py` only prints a starter message and is not used to run the dashboard.

## Data, training and artifacts

- Flood inference uses the checked-in classifier and fitted scaler under [`src/models/flood/`](src/models/flood/). The training notebook is [`flood_pred.ipynb`](src/model_training/Flood_model_train/flood_pred.ipynb); it references externally stored Colab datasets rather than a dataset shipped here.
- Forest inference uses [`lgb_final.pkl`](src/models/forest/lgb_final.pkl), with threshold and feature summary in [`lgb_final_config.json`](src/models/forest/lgb_final_config.json). The notebook [`forest_det.ipynb`](src/model_training/Forest_model_train/forest_det.ipynb) contains experiments and output for U-Net and LightGBM approaches; the current web app specifically loads the LightGBM artifact.
- The forest notebook documents 35 features and a threshold selected using grouped cross-validation, with an evaluation on seven held-out patches in its recorded output. That notebook output is experiment evidence, not a guarantee of current app performance or independent validation.
- The external training datasets, a reproducible training command in this repository, and model provenance/version manifests are not provided. Reproducing or retraining therefore requires locating the source data, installing the notebook-specific packages, and adapting the notebook's Colab/Google Drive paths.

## Configuration and dependencies

There are no application environment variables or `.env` configuration in the runtime code. Models and static files are resolved relative to `src/app.py`; the host and port are fixed at `127.0.0.1:8000` in its script entry point.

| Dependency | Use | Needed for |
| --- | --- | --- |
| FastAPI, Uvicorn, `python-multipart` | HTTP app, local server and multipart uploads | App runtime |
| NumPy, pandas, SciPy, Pillow | Feature/data handling, neighborhood statistics and PNG creation | App runtime |
| joblib, scikit-learn, LightGBM | Loading and running the serialized estimators/scaler | App runtime |
| GeoPandas, Rasterio, TensorFlow/Keras, OpenCV, Streamlit | Declared by project metadata; not imported by the active `src/app.py` entry point | Not required by the quick-start inference command; may be relevant to experiments or other future work |

The forest upload format relies on Python serialization compatibility. The committed model files are required at runtime; if any are absent or incompatible, that model's status will be false. Initial package installation requires package access or a populated package cache; subsequent model inference has no external API/data dependency. The training notebooks use Google Colab/Drive and external datasets, and the recorded U-Net experiment also fetches pretrained ImageNet weights when available, so notebook retraining is not an offline workflow as committed.

## Development, testing and troubleshooting

No test, lint, formatting, build, or CI commands are configured in the repository. No automated tests are present, so the status endpoint is a useful manual startup check but does not verify prediction correctness or scientific performance.

| Symptom | Check |
| --- | --- |
| Status reports a model not loaded | Read the `errors` field from `/api/health`; confirm the relevant `.pkl` artifact exists under `src/models/` and that the installed joblib, scikit-learn and LightGBM versions can load it. |
| Upload request fails before reaching the route | Confirm `python-multipart` is installed and the server is running. |
| Flood response lists many missing fields | Check the CSV column spellings against the 27 feature names above; ensure values are numeric and dates parse. Missing values are mean-imputed, not rejected. |
| Forest upload returns HTTP 400 | Confirm the file is trusted and deserializable, contains a 3-D image array with at least 11 bands, and follows the expected channel layout. |
| Install fails on a platform | The repo does not document platform-specific wheel support or record verified OS versions. Check package installation output and Python version; geospatial and ML packages in project metadata are not needed for the minimal inference install. |
| Page cannot reach API | Start `src/app.py` and open the local `127.0.0.1:8000` address; the app is not configured for a different host/port or reverse proxy. |

For a non-destructive smoke check after installation, start the app and request `GET /api/health` or open the Status tab. This verifies server startup and artifact loading, not model accuracy. A flood smoke prediction can use the built-in form values. No safe sample `.pkl` upload is included, so a forest prediction smoke check requires a trusted compatible patch supplied by the developer.

## Known limitations and possible future work

**Confirmed limitations:**

- This is a local test GUI, not a production service or an operational flood warning system. No authentication, authorization, persistence, monitoring, rate limiting, or deployment setup is implemented.
- Flood inputs are not range-checked and missing fields are silently made scoreable using training means (with missingness reported). The service does not collect current weather or terrain data.
- Forest uploads use unsafe deserialization for untrusted files, accept no upload-size limit, and trust patch bands/layout without geospatial metadata or coordinate reference checks.
- The model training datasets are not included, notebook paths are specific to Google Colab/Drive, and there is no automated training/evaluation pipeline or regression test suite.
- Committed experiment outputs include evaluation on a small patch split; the repository does not provide external validation evidence, calibrated confidence guarantees, or a quantified deployment domain.
- The app returns flood row details as JSON and PNGs as data URLs, with no server-side export storage. Flood response rows are capped at 50,000 even though summary counts cover all input rows.

**Possible improvements (not implemented):** add safe input formats and serialization handling, explicit bounds/schema validation, test fixtures and automated checks, training/data provenance, model version compatibility checks, and a documented production deployment/security model. These are recommendations, not existing project features.

No license or contribution policy is present in the repository; check with the maintainers before reuse or redistribution.
