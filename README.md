# Deforestation and Flood Prediction

This project provides a local web interface for two environmental machine-learning workflows. A Random Forest classifier estimates the probability of flooding for a location and date. A LightGBM model classifies each valid pixel in a multispectral satellite patch as forest or non-forest. The forest workflow measures forest cover for one image. Monitoring deforestation requires comparing comparable patches from different dates.

## Run the application

The inference dependencies below were verified with Python 3.10. These commands work in PowerShell from the repository root. The bundled models are loaded when the server starts.

```powershell
git clone https://github.com/BYDiii-Hashmanii/Deforestation_and_Flood_Prediction.git
cd Deforestation_and_Flood_Prediction
python -m venv .venv
.venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart joblib numpy pandas pillow scipy scikit-learn==1.6.1 lightgbm
.venv\Scripts\python.exe src/app.py
```

On macOS or Linux, use `.venv/bin/python` in the last two commands. Open [the local dashboard](http://127.0.0.1:8000/) and use the **Status** tab to confirm both models loaded. The [interactive API documentation](http://127.0.0.1:8000/docs) is also available. The application entry point is `src/app.py`.

## Flood prediction

1. Open the **Flood** tab. Use the prefilled example to try a single prediction, enter measurements for your location, or select a CSV to predict for multiple rows. Use **Download template** for the expected CSV headers. When a CSV is selected, the app uses it in place of the manual form.
2. Set the flood probability threshold. The default is **0.50**. A probability at or above the threshold produces class `1` (flood).
3. Select **Run flood model**. Each result includes `flood_probability`, `flood_prediction` (`0` or `1`), and `missing_fields`. The dashboard also reports the number of predicted floods, the mean probability, and how many rows had missing inputs. The browser displays up to 500 rows and its CSV export contains up to 50,000 rows. Summary counts cover the full input.

The model uses 27 numeric features. The first 21 describe the location and environmental conditions. A `date` in `YYYY-MM-DD` format supplies the remaining six features if those columns are absent. The optional `region_id` and `cell_id` columns identify rows in the results.

| Input group | Columns |
| --- | --- |
| Coordinates | `latitude`, `longitude` |
| Land cover | `dw_built`, `dw_crops`, `dw_grass`, `dw_trees`, `dw_water` |
| Terrain and water history | `elevation`, `hand` (height above nearest drainage), `slope`, `upstream_area_km2`, `water_occurrence` |
| Rainfall and runoff | `rain_1d`, `rain_3d`, `rain_7d`, `rain_14d`, `rain_30d`, `rain_prev7d`, `runoff_7d_mm` |
| Soil moisture | `soil_moist_l1`, `soil_moist_l2` |
| Date features | `year`, `month`, `day`, `day_of_year`, `month_sin`, `month_cos` |

The backend converts inputs to numbers, reports missing or nonnumeric entries, and fills them with the corresponding training means. It then applies the saved `StandardScaler` and calls the Random Forest classifier for the flood probability. Use the same feature definitions and units as the training data when preparing measurements. Check `missing_fields` before interpreting a prediction because absent measurements are replaced with training averages.

## Forest cover mapping

1. Open the **Forest** tab and choose a **trusted** `.pkl` satellite patch. The training notebooks use arrays with shape `(256, 256, 11)` and channels in `B1` through `B11` order. A patch can be a NumPy array, an `(image, label_mask)` tuple, or a dictionary with an image array and an optional label mask.
2. Set the classification threshold and select **Run forest model**. The default is **0.36**. Valid pixels with a probability above this threshold are marked as forest.
3. Inspect the RGB preview, predicted mask, and overlay. The app reports the percentage of valid pixels classified as forest. Download the mask and overlay as PNGs and the statistics as CSV.

The backend builds 35 features per pixel from 11 input bands, four spectral indices (NDVI, NDWI, NBR, and NDBI), and local means and standard deviations. These texture statistics use 5×5 and 15×15 windows over B4, B5, B6, NDVI, and NDWI. Pixels with all 11 bands equal to zero are treated as NoData and excluded from forest cover calculations.

An optional label mask can be supplied with shape `(height, width)` and values `0` for NoData, `1` for non-forest, and `2` for forest. With this mask, the app also returns reference forest cover, forest intersection over union (IoU), mean IoU across the two classes, and pixel accuracy.

The upload handler uses Python deserialization, which can execute code from a file. Keep the application local and open only patches you created or obtained from a trusted source.

## API endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /` | Serve the dashboard. |
| `GET /docs` | Open the FastAPI request and response explorer. |
| `GET /api/health` | Check model load status and errors, list flood features, and read the default forest threshold. |
| `GET /api/flood/template` | Download the flood CSV header. |
| `POST /api/flood/predict` | Send a multipart `file` (CSV) or `rows_json` (JSON array encoded as text), with an optional `threshold`. |
| `POST /api/forest/predict` | Send a multipart `file` (satellite patch) and an optional `threshold`. The JSON response includes statistics and PNG data URLs. |

For example, submit a prepared flood CSV from PowerShell with the server running.

```powershell
curl.exe -F "file=@measurements.csv" -F "threshold=0.5" http://127.0.0.1:8000/api/flood/predict
```

## Source, models, and training

| Path | Contents |
| --- | --- |
| [src/app.py](src/app.py) | FastAPI routes, data preparation, model inference, and image generation. |
| [src/static/index.html](src/static/index.html) | Dashboard with manual entry, file upload, status, and result exports. |
| [src/models/flood/](src/models/flood/) | Trained Random Forest classifier and fitted scaler used by the app. |
| [src/models/forest/](src/models/forest/) | Trained LightGBM classifier and configuration and split metadata from the training experiments. |
| [Flood training notebook](src/model_training/Flood_model_train/flood_pred.ipynb) | Loads the tabular dataset, prepares and scales features, trains and evaluates the Random Forest, and exports the artifacts. |
| [Forest training notebook](src/model_training/Forest_model_train/forest_det.ipynb) | Explores patch-based segmentation, including the pixel-feature and LightGBM workflow used by the app and U-Net experiments. |

The notebooks use Google Colab paths and external datasets. To retrain, supply the datasets and update the input and output paths in the notebooks. To run inference, use the bundled artifacts and provide your own measurements or trusted satellite patches. The dashboard does not fetch live rainfall, satellite imagery, or other inputs.
