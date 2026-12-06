# CarWorth Egypt — Vercel deployment

This directory contains the responsive CarWorth Egypt frontend, its FastAPI prediction backend, the fitted estimator and encoder, and the options/metrics metadata.

## Deploy

Vercel detects the FastAPI application from the root `app.py` and `requirements.txt`. Keep the default FastAPI routing so the app receives `/`, `/options`, and `/predict` directly.

## Model

The API loads `model.joblib`, `encoder.joblib`, and `meta.json` from this directory. The model is the Gradient Boosting model trained on 16,469 cleaned Egyptian used-car listings. The UI keeps saved estimates in browser local storage.
