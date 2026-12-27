"""Svetofor: yashil vaqt kutilayotgan oqimga qarab Webster usulida hisoblanadi, navbat simulyatsiyasi bilan tekshiriladi.

Faza = birga yashil bo'ladigan yo'nalishlar guruhi (masalan, qarama-qarshi yo'nalishlar).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Sozlama:
    min_yashil: int = 10
    max_yashil: int = 60
    sariq: int = 3
    hammasi_qizil: int = 2
    sikl_min: int = 40
    sikl_max: int = 120
    to_yinish: float = 0.5       # yashilda bir yo'nalishdan sekundiga o'tadigan mashina (0.5 = soatiga 1800)


def faza_oqimlari(oqimlar, fazalar):
    """Har bir faza uchun eng yuklangan yo'nalish oqimi (faza shu yo'nalishga qarab belgilanadi)."""
    return [max(oqimlar[i] for i in f) for f in fazalar]


def _taqsimla(jami, ulush, lo, hi):
    """`jami` sekundni ulushlarga qarab bo'ladi, har biri [lo, hi] orasida qoladi."""
    n = len(ulush)
    g = [None] * n
    qoldiq = jami
    while True:
        erkin = [i for i in range(n) if g[i] is None]
        if not erkin:
            return g
        s = sum(ulush[i] for i in erkin)
        qiym = {i: qoldiq * (ulush[i] / s if s else 1 / len(erkin)) for i in erkin}
        past = [i for i in erkin if qiym[i] < lo]
        yuqori = [i for i in erkin if qiym[i] > hi]
        if past:
            for i in past:
                g[i] = lo
                qoldiq -= lo
        elif yuqori:
            for i in yuqori:
                g[i] = hi
                qoldiq -= hi
        else:
            for i in erkin:
                g[i] = qiym[i]
            return g


def moslashuvchan_yashil(faza_oqim, interval_sek, s=Sozlama()):
    """faza_oqim: har bir faza uchun interval ichida kutilayotgan mashina soni. Yashil vaqtlar (soniya) qaytaradi."""
    n = len(faza_oqim)
    yoqotish = n * (s.sariq + s.hammasi_qizil)
    y = [max(0.0, q) / interval_sek / s.to_yinish for q in faza_oqim]     # oqim nisbati
    Y = sum(y)
    sikl = s.sikl_max if Y >= 0.9 else (1.5 * yoqotish + 5) / (1 - Y)     # Webster formulasi
    sikl = min(max(sikl, s.sikl_min), s.sikl_max)
    ulush = y if Y > 0 else [1] * n
    g = _taqsimla(sikl - yoqotish, ulush, s.min_yashil, s.max_yashil)
    return [int(round(v)) for v in g]


def qat_iy_yashil(n_faza, vaqt=30):
    return [vaqt] * n_faza


class Svetofor:
    """Fazalar ketma-ket yashil bo'ladi: yashil -> sariq -> hammasi qizil -> keyingi faza."""

    def __init__(self, yashil, fazalar, nomlar, s=Sozlama()):
        self.yashil = list(yashil)
        self.fazalar = fazalar
        self.nomlar = nomlar
        self.s = s
        self.boshlanish = []
        t = 0
        for g in self.yashil:
            self.boshlanish.append(t)
            t += g + s.sariq + s.hammasi_qizil
        self.sikl = t
        self.faza_of = {i: p for p, f in enumerate(fazalar) for i in f}

    def _faza_holati(self, p, t):
        b, g = self.boshlanish[p], self.yashil[p]
        if b <= t < b + g:
            return "yashil", b + g - t
        if b + g <= t < b + g + self.s.sariq:
            return "sariq", b + g + self.s.sariq - t
        return "qizil", (b - t) % self.sikl

    def holat(self, t):
        """t soniyadagi holat: har yo'nalish uchun rang va keyingi o'zgarishgacha qolgan vaqt."""
        t %= self.sikl
        natija = []
        for i, nom in enumerate(self.nomlar):
            rang, qolgan = self._faza_holati(self.faza_of[i], t)
            natija.append({"nom": nom, "rang": rang, "qolgan": int(qolgan)})
        return natija


def simulyatsiya(yashil, fazalar, oqimlar, interval_sek, s=Sozlama(), davomiylik=3600):
    """Navbat simulyatsiyasi (sekundma-sekund). Mashinalar tekis keladi, yashilda to'yinish tezligida ketadi.
    Qaytaradi: (navbat massivi [sekund x yo'nalish], o'rtacha kutish soniyada). Taxminiy model."""
    n = len(oqimlar)
    sv = Svetofor(yashil, fazalar, [str(i) for i in range(n)], s)
    kelish = [max(0.0, q) / interval_sek for q in oqimlar]
    q = [0.0] * n
    navbat = np.zeros((davomiylik, n))
    for t in range(davomiylik):
        holat = sv.holat(t)
        for i in range(n):
            q[i] += kelish[i]
            if holat[i]["rang"] == "yashil":
                q[i] = max(0.0, q[i] - s.to_yinish)
            navbat[t, i] = q[i]
    jami_kelish = sum(kelish) * davomiylik
    kutish = float(navbat.sum() / jami_kelish) if jami_kelish > 0 else 0.0     # Little qonuni
    return navbat, kutish
