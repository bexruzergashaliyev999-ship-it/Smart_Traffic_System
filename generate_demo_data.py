"""Video bo'lmaganda dashboard va bashoratni sinash uchun sun'iy (demo) transport oqimi yaratadi.
Ishga tushirish:  python generate_demo_data.py
"""
import numpy as np
import pandas as pd

from traffic_analysis import SINFLAR, daraja, saqlash, tirbandlik_indeksi


def yarat(kunlar=14, qadam_min=5, seed=42, yonalish_soni=4):
    """Chorraha ma'lumoti: 4 yo'nalish (1 va 3 qarama-qarshi, 2 va 4 qarama-qarshi)."""
    rng = np.random.default_rng(seed)
    oxir = pd.Timestamp.now().floor("D")
    idx = pd.date_range(oxir - pd.Timedelta(days=kunlar), oxir, freq=f"{qadam_min}min", inclusive="left")
    soat = np.asarray(idx.hour) + np.asarray(idx.minute) / 60
    dam_olish = np.asarray(idx.dayofweek) >= 5

    tepa = lambda m, w: np.exp(-0.5 * ((soat - m) / w) ** 2)
    asos = 0.12 + 0.95 * tepa(8.5, 1.2) + 1.0 * tepa(18, 1.5) + 0.35 * tepa(13, 2)   # ertalab va kechki "pik"
    asos = asos * np.where(dam_olish, 0.6, 1.0)
    jami_mu = 100 * asos * (qadam_min / 5)

    # 1-3 yo'nalishlar ertalab, 2-4 yo'nalishlar kechqurun gavjumroq
    ns = 1 + 0.35 * tepa(8.5, 1.5) - 0.30 * tepa(18, 1.5)
    ew = 2 - ns
    vazn = np.array([ns, ew, ns, ew])[:yonalish_soni].T
    vazn = vazn / vazn.sum(axis=1, keepdims=True)
    yon = np.column_stack([rng.poisson(jami_mu * vazn[:, i]) for i in range(yonalish_soni)])
    jami = yon.sum(axis=1)
    sinf = rng.multinomial(jami, [0.82, 0.06, 0.07, 0.05])

    zichlik = np.clip(2 + 0.26 * jami / (qadam_min / 5) + rng.normal(0, 1.5, len(idx)), 0, None)
    tezlik = np.clip(0.17 * (1 - 0.85 * np.minimum(1, jami / (150 * qadam_min / 5))) + rng.normal(0, 0.01, len(idx)), 0.01, None)
    indeks = [tirbandlik_indeksi(z, t) for z, t in zip(zichlik, tezlik)]

    df = pd.DataFrame({"vaqt": idx, "jami": jami})
    for i, s in enumerate(SINFLAR):
        df[s] = sinf[:, i]
    for i in range(yonalish_soni):
        df[f"yonalish_{i + 1}"] = yon[:, i]
    df["zichlik"] = zichlik.round(2)
    df["tezlik"] = tezlik.round(4)
    df["tirbandlik_indeksi"] = indeks
    df["daraja"] = [daraja(v) for v in indeks]
    return df


if __name__ == "__main__":
    # haqiqiy ma'lumot (traffic_data.csv) bilan aralashib ketmasligi uchun alohida faylga yoziladi
    df = saqlash(yarat(), "data/demo_data.csv", "data/demo.db")
    print(f"{len(df)} ta qator yozildi: data/demo_data.csv va data/demo.db")
