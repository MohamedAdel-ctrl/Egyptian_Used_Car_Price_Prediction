"""FastAPI wrapper around the trained Egyptian used-car price model.
Run:  uvicorn app:app --reload      (docs at http://127.0.0.1:8000/docs)
"""
import json, pathlib
import joblib, pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = pathlib.Path(__file__).parent
CURRENT_YEAR = 2026
CATS = ["Brand", "Model", "Color", "Fuel", "Trasmission", "Gov"]   # 'Trasmission' spelled as in the dataset
FEATS = CATS + ["Year", "Kilometers", "Car_Age", "Km_per_Year"]
BAND = 0.14   # median absolute % error on the test set (~14%)

model = joblib.load(HERE / "model.joblib")
encoder = joblib.load(HERE / "encoder.joblib")
meta = json.load(open(HERE / "meta.json", encoding="utf-8"))

imp = dict(zip(FEATS, model.feature_importances_))
DRIVERS = sorted([
    {"label": "Brand", "pct": imp["Brand"]},
    {"label": "Age & year", "pct": imp["Year"] + imp["Car_Age"]},
    {"label": "Model", "pct": imp["Model"]},
    {"label": "Mileage & usage", "pct": imp["Kilometers"] + imp["Km_per_Year"]},
], key=lambda d: -d["pct"])
DRIVERS = [{"label": d["label"], "pct": round(d["pct"] * 100)} for d in DRIVERS]

app = FastAPI(title="CarWorth Egypt – price API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class CarIn(BaseModel):
    brand: str
    model: str
    year: int = Field(ge=1950, le=2026)
    kilometers: int = Field(ge=0, le=2_000_000)
    fuel: str = "gas"
    transmission: str = "automatic"
    color: str = "Silver"
    governorate: str = "Cairo"


@app.get("/options")
def options():
    """Everything the dropdowns / chips on screens 03 and 04 need."""
    return {k: meta[k] for k in ["brands", "brand_models", "colors", "fuels", "transmissions", "govs", "year_min", "year_max", "brand_medians", "median_price", "within20"]} | {
        "metrics": meta["metrics"], "best_model": meta["best_model"], "rows": meta["rows"],
        "median_abs_pct_err": meta["median_abs_pct_err"], "drivers": DRIVERS}


@app.post("/predict")
def predict(car: CarIn):
    row = pd.DataFrame([{
        "Brand": car.brand, "Model": car.model, "Color": car.color, "Fuel": car.fuel.lower(),
        "Trasmission": car.transmission.lower(), "Gov": car.governorate,
        "Year": car.year, "Kilometers": car.kilometers}])
    age = max(CURRENT_YEAR - car.year, 0)
    row["Car_Age"] = age
    row["Km_per_Year"] = car.kilometers / (age or 1)
    warnings = [f"'{c}' value not seen in training data" for c, v in
                zip(CATS, [car.brand, car.model, car.color, car.fuel.lower(), car.transmission.lower(), car.governorate])
                if v not in set(encoder.categories_[CATS.index(c)])]
    row[CATS] = encoder.transform(row[CATS].astype(str))
    price = float(model.predict(row[FEATS])[0])
    price = max(price, 30_000)
    return {"price": round(price), "low": round(price * (1 - BAND)), "high": round(price * (1 + BAND)),
            "currency": "EGP", "drivers": DRIVERS, "warnings": warnings}


# Serve the web app from the same server (must stay last so API routes win)
app.mount("/", StaticFiles(directory=HERE / "static", html=True), name="static")
