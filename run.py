from pathlib import Path
import json, io, zipfile, urllib.request, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix, silhouette_score
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn.calibration import CalibratedClassifierCV
import joblib

SEED = 42
plt.style.use("seaborn-v0_8-whitegrid")

def download_member(url, filename, local=None):
    """Read a user-supplied file/ZIP or download the official dataset."""
    if local:
        payload = Path(local).read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read()
    if zipfile.is_zipfile(io.BytesIO(payload)):
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            matches = [n for n in archive.namelist() if n.rsplit("/",1)[-1].lower() == filename.lower()]
            if len(matches) != 1:
                raise ValueError(f"Expected one {filename}; found {matches}. Download the dataset manually.")
            return io.BytesIO(archive.read(matches[0]))
    return io.BytesIO(payload)

def audit(df, out):
    report = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(), "unique": df.nunique()})
    report.to_csv(out / "data_quality.csv")
    print(f"Rows: {len(df):,}; columns: {df.shape[1]}; exact duplicate rows: {df.duplicated().sum():,}")
    print(report.to_string())
    return report

def save_plot(out, name):
    plt.tight_layout()
    plt.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close()

def save_json(out, name, obj):
    (out / name).write_text(json.dumps(obj, indent=2, default=lambda x: x.item() if hasattr(x,"item") else str(x)), encoding="utf-8")

def metrics_reg(y, p):
    return {"mae": float(mean_absolute_error(y,p)), "rmse": float(np.sqrt(mean_squared_error(y,p))), "r2": float(r2_score(y,p))}

def bootstrap_mae(y, p, n=500):
    rng=np.random.default_rng(SEED)
    errors=np.abs(np.asarray(y)-np.asarray(p))
    return np.quantile([rng.choice(errors,len(errors),replace=True).mean() for _ in range(n)],[.025,.975]).tolist()

URL="https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
def load_data(local=None):
    df=pd.read_csv(download_member(URL,"day.csv",local),parse_dates=["dteday"]).sort_values("dteday")
    if df.dteday.duplicated().any() or not (df.dteday.diff().dropna()==pd.Timedelta(days=1)).all():
        raise ValueError("Daily series must be unique and contiguous")
    return df

def lag_features(df):
    z=df.copy()
    z["weekday_sin"]=np.sin(2*np.pi*z.dteday.dt.dayofweek/7)
    z["weekday_cos"]=np.cos(2*np.pi*z.dteday.dt.dayofweek/7)
    z["month_sin"]=np.sin(2*np.pi*z.dteday.dt.month/12)
    z["month_cos"]=np.cos(2*np.pi*z.dteday.dt.month/12)
    z["lag1"]=z.cnt.shift(1); z["lag7"]=z.cnt.shift(7)
    z["rolling7"]=z.cnt.shift(1).rolling(7).mean()
    features=["weekday_sin","weekday_cos","month_sin","month_cos","holiday","workingday","lag1","lag7","rolling7"]
    return z.dropna(subset=features).set_index("dteday"),features

def fit_regression(df, target, out, *, temporal=False, features=None):
    X = df[features] if features else df.drop(columns=[target])
    y = df[target]
    if temporal:
        cut=int(len(X)*.8)
        Xtr,Xte,ytr,yte=X.iloc[:cut],X.iloc[cut:],y.iloc[:cut],y.iloc[cut:]
        cv=TimeSeriesSplit(n_splits=4)
    else:
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED)
        cv=KFold(n_splits=5,shuffle=True,random_state=SEED)
    prep=Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    models={
        "baseline_median":DummyRegressor(strategy="median"),
        "ridge":Ridge(alpha=1.0),
        "random_forest":RandomForestRegressor(n_estimators=120,min_samples_leaf=4,n_jobs=1,random_state=SEED),
        "gradient_boosting":HistGradientBoostingRegressor(max_iter=160,max_leaf_nodes=15,random_state=SEED)
    }
    candidates={name:Pipeline([("preprocess",clone(prep)),("model",model)]) for name,model in models.items()}
    rows=[]
    for name,model in candidates.items():
        scores=-cross_val_score(model,Xtr,ytr,cv=cv,scoring="neg_mean_absolute_error",n_jobs=1)
        rows.append({"model":name,"cv_mae":scores.mean(),"cv_mae_sd":scores.std()})
    scores=pd.DataFrame(rows).sort_values("cv_mae")
    scores.to_csv(out/"model_comparison.csv",index=False)
    best=str(scores.iloc[0]["model"])
    fitted=candidates[best].fit(Xtr,ytr)
    baseline=candidates["baseline_median"].fit(Xtr,ytr)
    p=fitted.predict(Xte)
    bp=baseline.predict(Xte)
    results={"selected_model":best,"train_n":len(Xtr),"test_n":len(Xte),"test":metrics_reg(yte,p),"baseline_test":metrics_reg(yte,bp)}
    if not temporal: results["test_mae_bootstrap_95_ci"]=bootstrap_mae(yte,p)
    save_json(out,"metrics.json",results)
    pd.DataFrame({"actual":np.asarray(yte),"predicted":p,"residual":np.asarray(yte)-p},index=Xte.index).to_csv(out/"predictions.csv")
    plt.figure(figsize=(7,4))
    plt.scatter(yte,p,alpha=.5,s=14); lo=min(yte.min(),p.min()); hi=max(yte.max(),p.max()); plt.plot([lo,hi],[lo,hi],"k--")
    plt.xlabel("Observed"); plt.ylabel("Predicted"); plt.title("Held-out predictions")
    save_plot(out,"actual_vs_predicted.png")
    imp=permutation_importance(fitted,Xte,yte,scoring="neg_mean_absolute_error",n_repeats=5,random_state=SEED,n_jobs=1)
    importance=pd.DataFrame({"feature":X.columns,"mae_increase":imp.importances_mean}).sort_values("mae_increase",ascending=False)
    importance.to_csv(out/"permutation_importance.csv",index=False)
    plt.figure(figsize=(7,4)); importance.head(10).sort_values("mae_increase").plot.barh(x="feature",y="mae_increase",legend=False,ax=plt.gca()); plt.xlabel("Increase in MAE after shuffling")
    save_plot(out,"feature_importance.png")
    joblib.dump(fitted,out/"model.joblib",compress=3)
    print(scores.to_string(index=False)); print(json.dumps(results,indent=2))
    return results, Xte, yte, p

def run(out,local=None):
    df=load_data(local); audit(df,out); z,features=lag_features(df)
    results,Xte,yte,p=fit_regression(z,"cnt",out,temporal=True,features=features)
    seasonal=Xte["lag7"]
    results["seasonal_naive_test"]=metrics_reg(yte,seasonal)
    results["forecast_protocol"]="Rolling next-day; lags populated from observed earlier days; model fixed after training."
    save_json(out,"metrics.json",results)
    pd.DataFrame({"actual":yte,"model":p,"seasonal_naive":seasonal}).to_csv(out/"daily_forecasts.csv")
    plt.figure(figsize=(10,4)); plt.plot(yte.index,yte,label="Observed"); plt.plot(yte.index,p,label="Model",alpha=.85); plt.plot(yte.index,seasonal,label="Seasonal naive",alpha=.55); plt.legend(); plt.ylabel("Daily rentals"); save_plot(out,"forecast_vs_actual.png")
    by=pd.DataFrame({"actual":yte,"prediction":p}); by["abs_error"]=(by.actual-by.prediction).abs(); by["weekday"]=by.index.day_name(); by.groupby("weekday").abs_error.agg(["size","mean"]).to_csv(out/"error_by_weekday.csv")
    print(json.dumps(results,indent=2)); return results

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Run the real-data analytical workflow")
    parser.add_argument("--data",default=None,help="Optional local dataset file or ZIP")
    parser.add_argument("--out",default="outputs")
    args=parser.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    run(out,args.data)
