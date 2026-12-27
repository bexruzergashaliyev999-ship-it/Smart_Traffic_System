"""Tirbandlik darajasini tahlil qiladi va natijani CSV hamda SQLite ga yozadi."""
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SINFLAR = ["mashina", "avtobus", "yuk_mashina", "mototsikl"]
DARAJALAR = ["Bo'sh", "O'rtacha", "Zich", "Tirband"]


def tirbandlik_indeksi(zichlik, tezlik, zichlik_maks=40, tezlik_normal=0.15):
    """0 (bo'sh) .. 1 (to'liq tirband). Zichlik ko'p va tezlik past bo'lsa indeks oshadi."""
    z = min(1.0, zichlik / zichlik_maks)
    s = 1.0 - min(1.0, tezlik / tezlik_normal)
    return round(0.6 * z + 0.4 * s, 3)


def daraja(indeks):
    if indeks < 0.25:
        return DARAJALAR[0]
    if indeks < 0.5:
        return DARAJALAR[1]
    if indeks < 0.75:
        return DARAJALAR[2]
    return DARAJALAR[3]


class Tahlilchi:
    """Video vaqti bo'yicha interval (masalan 60 soniya) ichidagi ma'lumotlarni yig'adi."""

    def __init__(self, chiziq_nomlari, interval_sek=60, boshlanish=None,
                 zichlik_maks=40, tezlik_normal=0.15):
        self.nomlar = list(chiziq_nomlari)
        self.interval = interval_sek
        self.boshlanish = boshlanish or datetime.now().replace(microsecond=0)
        self.zichlik_maks = zichlik_maks
        self.tezlik_normal = tezlik_normal
        self.yozuvlar = []
        self._int_boshi = None
        self._snap = None
        self._zichlik = []
        self._tezlik = []

    def _snapshot(self, sanagich):
        return sanagich.chiziq_jami(), sanagich.sinf_jami()

    def kadr(self, vaqt_sek, sanagich, zonadagi_soni, tezliklar):
        if self._int_boshi is None:
            self._int_boshi = 0.0   # video boshidan boshlab hisoblanadi
            self._snap = self._snapshot(sanagich)
        while vaqt_sek >= self._int_boshi + self.interval:
            self._yop(sanagich, self._int_boshi + self.interval)
        self._zichlik.append(zonadagi_soni)
        self._tezlik.extend(tezliklar)

    def _yop(self, sanagich, tugash_sek):
        ch0, sn0 = self._snap
        ch1, sn1 = self._snapshot(sanagich)
        yonalish = {f"yonalish_{i + 1}": ch1[n] - ch0[n] for i, n in enumerate(self.nomlar)}
        sinf = {s: sn1[s] - sn0[s] for s in SINFLAR}
        zichlik = float(np.mean(self._zichlik)) if self._zichlik else 0.0
        # tezlik o'lchanmagan bo'lsa (hech kim harakatlanmadi/yo'q) normal deb olinadi
        tezlik = float(np.mean(self._tezlik)) if self._tezlik else self.tezlik_normal
        indeks = tirbandlik_indeksi(zichlik, tezlik, self.zichlik_maks, self.tezlik_normal)
        self.yozuvlar.append({
            "vaqt": self.boshlanish + timedelta(seconds=self._int_boshi),
            "jami": sum(yonalish.values()),
            **sinf, **yonalish,
            "zichlik": round(zichlik, 2),
            "tezlik": round(tezlik, 4),
            "tirbandlik_indeksi": indeks,
            "daraja": daraja(indeks),
        })
        self._int_boshi = tugash_sek
        self._snap = (ch1, sn1)
        self._zichlik, self._tezlik = [], []

    def yakunla(self, vaqt_sek, sanagich):
        """Oxirgi to'liqmas interval kamida yarmi o'tgan bo'lsagina yoziladi (aks holda sonlar kam chiqadi)."""
        if self._int_boshi is not None and vaqt_sek - self._int_boshi >= self.interval / 2:
            self._yop(sanagich, vaqt_sek)

    def dataframe(self):
        return pd.DataFrame(self.yozuvlar)


def oqish(csv_yoli):
    df = pd.read_csv(csv_yoli, parse_dates=["vaqt"])
    return df.sort_values("vaqt").reset_index(drop=True)


def saqlash(df, csv_yoli="data/traffic_data.csv", db_yoli="data/traffic.db"):
    """Yangi qatorlarni eskilariga qo'shadi (bir xil vaqt bo'lsa yangisi qoladi)."""
    csv_yoli = Path(csv_yoli)
    csv_yoli.parent.mkdir(parents=True, exist_ok=True)
    if csv_yoli.exists():
        df = pd.concat([oqish(csv_yoli), df])
    df = df.drop_duplicates("vaqt", keep="last").sort_values("vaqt").reset_index(drop=True)
    df.to_csv(csv_yoli, index=False)
    with sqlite3.connect(db_yoli) as con:
        df.assign(vaqt=df["vaqt"].astype(str)).to_sql("oqim", con, if_exists="replace", index=False)
    return df
