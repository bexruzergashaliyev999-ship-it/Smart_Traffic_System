"""Mashinalarni sanash: sanash chizig'ining bir tomonidan ikkinchisiga o'tganlar hisoblanadi, zonadagilar zichlikni beradi."""
from collections import Counter
from dataclasses import dataclass


@dataclass
class Chiziq:
    nom: str
    a: tuple            # boshlanish nuqtasi (x, y), kadrga nisbatan 0..1
    b: tuple            # tugash nuqtasi
    tomon: int = None   # None = ikki tomonlama, +1 yoki -1 = faqat bir yo'nalish


def _yo(a, b, c):
    """c nuqta a->b chiziqning qaysi tomonida (ishorasi bilan)."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def kesma_ichida(p, a, b, zaxira=0.05):
    """p nuqtaning a-b chizig'idagi proyeksiyasi kesma ichidami (chetlariga ozgina zaxira bilan)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    uzunlik2 = dx * dx + dy * dy
    if uzunlik2 == 0:
        return False
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / uzunlik2
    return -zaxira <= t <= 1 + zaxira


def poligonda(nuqta, poligon):
    """Nuqta poligon ichidami (ray casting)."""
    x, y = nuqta
    ichida = False
    n = len(poligon)
    for i in range(n):
        x1, y1 = poligon[i]
        x2, y2 = poligon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            ichida = not ichida
    return ichida


class Sanagich:
    def __init__(self, chiziqlar, olcham, zona=None):
        w, h = olcham
        self.chiziqlar = [
            Chiziq(c.nom, (c.a[0] * w, c.a[1] * h), (c.b[0] * w, c.b[1] * h), c.tomon)
            for c in chiziqlar
        ]
        self.zona = [(x * w, y * h) for x, y in zona] if zona else None
        self.sana = {c.nom: Counter() for c in self.chiziqlar}   # chiziq -> {sinf: soni}
        self._tomon = {}                                         # (id, chiziq) -> oxirgi ma'lum tomon
        self._otgan = set()                                      # bir mashina bir chiziqda 1 marta

    def yangila(self, id, sinf, nuqta):
        """Mashina chiziqning bir tomonidan ikkinchisiga o'tgan bo'lsa sanaydi.
        Tomon almashuvi kuzatiladi, shuning uchun o'tish paytida bir-ikki kadr aniqlanmay qolsa ham sanaladi."""
        for c in self.chiziqlar:
            kalit = (id, c.nom)
            hozir = 1 if _yo(c.a, c.b, nuqta) > 0 else -1
            oldingi = self._tomon.get(kalit)
            self._tomon[kalit] = hozir
            if oldingi is None or oldingi == hozir or kalit in self._otgan:
                continue
            if kesma_ichida(nuqta, c.a, c.b) and c.tomon in (None, hozir):
                self._otgan.add(kalit)
                self.sana[c.nom][sinf] += 1

    def zonada(self, nuqta):
        return True if self.zona is None else poligonda(nuqta, self.zona)

    def chiziq_jami(self):
        return {nom: sum(s.values()) for nom, s in self.sana.items()}

    def sinf_jami(self):
        jami = Counter()
        for s in self.sana.values():
            jami.update(s)
        return jami
