"""Tirbandlikni bashorat qiladi: ARIMA (vaqt qatori) + Random Forest, ikkalasining o'rtachasi."""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA

from traffic_analysis import DARAJALAR


MAKS_TARIX = 800    # modelga beriladigan eng ko'p oxirgi intervallar (tezlik uchun)


def seriya_tayyorla(df, ustun="jami"):
    """Vaqt bo'yicha tekis (bir xil qadamli) qator tayyorlaydi."""
    s = pd.Series(df[ustun].astype(float).values, index=pd.to_datetime(df["vaqt"])).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if len(s) >= 3:
        qadam = s.index.to_series().diff().median()
        if pd.notna(qadam) and qadam > pd.Timedelta(0):
            s = s.resample(qadam).mean().interpolate(limit_direction="both")
    return s.iloc[-MAKS_TARIX:]


def _vaqt_belgilari(index):
    soat = np.asarray(index.hour) + np.asarray(index.minute) / 60
    return np.c_[np.sin(2 * np.pi * soat / 24), np.cos(2 * np.pi * soat / 24),
                 (np.asarray(index.dayofweek) >= 5).astype(float)]


def _kelajak_indeksi(s, qadam):
    freq = s.index[-1] - s.index[-2]
    return pd.DatetimeIndex([s.index[-1] + freq * (k + 1) for k in range(qadam)])


def arima_bashorat(s, qadam):
    order = (2, 0, 2) if len(s) >= 30 else (1, 0, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        natija = ARIMA(s.values, order=order, trend="c").fit()
        return np.clip(natija.forecast(qadam), 0, None)


def rf_bashorat(s, qadam, lag=6):
    n = len(s)
    lag = max(1, min(lag, n // 3))
    if n < lag + 5:
        raise ValueError("RF uchun ma'lumot yetarli emas")
    y = s.values
    belgi = _vaqt_belgilari(s.index)
    X = np.array([np.r_[y[t - lag:t][::-1], belgi[t]] for t in range(lag, n)])
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(X, y[lag:])

    kelajak = _kelajak_indeksi(s, qadam)
    kb = _vaqt_belgilari(kelajak)
    oyna = list(y[-lag:][::-1])          # eng yangisi birinchi
    chiqish = []
    for k in range(qadam):
        p = float(model.predict([np.r_[oyna[:lag], kb[k]]])[0])
        chiqish.append(max(0.0, p))
        oyna.insert(0, p)
    return np.array(chiqish)


def _ikkalasi(s, qadam):
    """(arima, rf) bashoratlari; ishlamasa None."""
    a = r = None
    try:
        a = arima_bashorat(s, qadam)
    except Exception:
        pass
    try:
        r = rf_bashorat(s, qadam)
    except Exception:
        pass
    return a, r


def _ansambl(a, r, qadam, s, vazn=None):
    """ARIMA va RF ning vaznli o'rtachasi (vazn yo'q bo'lsa teng)."""
    q = [(x, (vazn or {}).get(k, 1.0)) for k, x in (("arima", a), ("rf", r)) if x is not None]
    if not q:
        return np.full(qadam, float(s.mean()))
    return np.average([x for x, _ in q], axis=0, weights=[w for _, w in q])


def baholash(s, qadam=6, soni=3):
    """Modellarni o'tmishda sinaydi: oxirgi 20% ichidagi `soni` ta nuqtadan keyingi `qadam` intervalni bashorat qilib,
    haqiqiy qiymat bilan solishtiradi (MAE: o'rtacha xato, mashina soni). Aynan foydalanishdagi gorizontda baholanadi.
    Qaytaradi: (xatolar, ansambl vaznlari). Vazn = 1/MAE: aniqroq model ko'proq hissa qo'shadi."""
    n = len(s)
    if n < 20 + qadam:
        return None, None
    n_test = max(qadam + 1, int(n * 0.2))
    boshlar = np.linspace(n - n_test, n - qadam, soni).astype(int)
    farq = {"Oddiy (oxirgi qiymat)": [], "ARIMA": [], "Random Forest": []}
    haqiqiy, bash_a, bash_r, bash_n = [], [], [], []
    for b in boshlar:
        train, test = s.iloc[:b], s.iloc[b:b + qadam]
        a, r = _ikkalasi(train, qadam)
        haqiqiy.append(test.values)
        bash_n.append(np.full(qadam, train.iloc[-1]))
        bash_a.append(a)
        bash_r.append(r)
    mae = lambda ps: round(float(np.mean([np.mean(np.abs(h - p)) for h, p in zip(haqiqiy, ps)])), 2)
    xato = {"Oddiy (oxirgi qiymat)": mae(bash_n)}
    vazn = {}
    for nom, kalit, ps in (("ARIMA", "arima", bash_a), ("Random Forest", "rf", bash_r)):
        if all(p is not None for p in ps):
            xato[nom] = mae(ps)
            vazn[kalit] = 1 / max(xato[nom], 0.01)
    ans = [_ansambl(a, r, qadam, s, vazn) for a, r in zip(bash_a, bash_r)]
    xato["Ansambl"] = mae(ans)
    return xato, vazn


def bashorat(df, qadam=6, ustun="jami", baho=True):
    """Keyingi `qadam` ta interval uchun bashorat. Qaytaradi: (jadval, xatolar, ogohlantirish)."""
    s = seriya_tayyorla(df, ustun)
    if len(s) < 8:
        raise ValueError(f"Bashorat uchun kamida 8 ta interval kerak, hozir {len(s)} ta.")
    xato, vazn = baholash(s, qadam) if baho else (None, None)
    a, r = _ikkalasi(s, qadam)
    jadval = pd.DataFrame({
        "vaqt": _kelajak_indeksi(s, qadam),
        "arima": a if a is not None else np.nan,
        "random_forest": r if r is not None else np.nan,
        "ansambl": _ansambl(a, r, qadam, s, vazn),
    })
    ogoh = None
    if len(s) < 50:
        ogoh = "Ma'lumot kam (50 ta intervaldan kam), bashorat taxminiy. Ko'proq video tahlil qiling."
    return jadval, xato, ogoh


def yonalish_bashorat(df, qadam=6):
    """Har bir yo'nalish (yonalish_1, yonalish_2, ...) uchun ansambl bashorati."""
    return {u: bashorat(df, qadam, u, baho=False)[0]["ansambl"].values
            for u in df.columns if u.startswith("yonalish_")}


def daraja_bashorat(qiymat, tarix):
    """Bashorat qilingan mashina sonini tarixga solishtirib daraja beradi."""
    q25, q60, q85 = np.percentile(tarix, [25, 60, 85])
    if qiymat < q25:
        return DARAJALAR[0]
    if qiymat < q60:
        return DARAJALAR[1]
    if qiymat < q85:
        return DARAJALAR[2]
    return DARAJALAR[3]
