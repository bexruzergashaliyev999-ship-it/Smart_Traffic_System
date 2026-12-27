"""Mashinalar yo'lini (trayektoriyasini) saqlaydi va tezligini hisoblaydi."""
from collections import deque


def pastki_markaz(quti):
    """Mashinaning yerga tegib turgan nuqtasi (quti pastki o'rtasi)."""
    x1, y1, x2, y2 = quti
    return ((x1 + x2) / 2, y2)


class Kuzatuv:
    def __init__(self, fps, kadr_balandligi, tarix=15, eskirish=60):
        self.fps = fps
        self.balandlik = kadr_balandligi
        self.tarix = tarix            # har bir mashina uchun nechta oxirgi nuqta saqlanadi
        self.eskirish = eskirish      # shuncha kadr ko'rinmasa, mashina o'chiriladi
        self.izlar = {}               # id -> deque[(kadr_no, x, y)]
        self.oxirgi = {}              # id -> oxirgi ko'ringan kadr

    def yangila(self, obyektlar, kadr_no):
        """Har bir id uchun (oldingi_nuqta, hozirgi_nuqta) qaytaradi."""
        harakat = {}
        for o in obyektlar:
            nuqta = pastki_markaz(o.quti)
            iz = self.izlar.setdefault(o.id, deque(maxlen=self.tarix))
            oldingi = (iz[-1][1], iz[-1][2]) if iz else None
            iz.append((kadr_no, *nuqta))
            self.oxirgi[o.id] = kadr_no
            harakat[o.id] = (oldingi, nuqta)
        for i in [i for i, k in self.oxirgi.items() if kadr_no - k > self.eskirish]:
            self.izlar.pop(i, None)
            self.oxirgi.pop(i, None)
        return harakat

    def tezlik(self, id):
        """Tezlik: kadr balandligining bir soniyada necha ulushi (0.1 = sekundiga 10% balandlik).
        Ishonchli bo'lishi uchun kamida 4 ta nuqta kerak, aks holda None."""
        iz = self.izlar.get(id)
        if not iz or len(iz) < 4:
            return None
        k0, x0, y0 = iz[0]
        k1, x1, y1 = iz[-1]
        dt = (k1 - k0) / self.fps
        if dt <= 0:
            return None
        masofa = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        return masofa / dt / self.balandlik

    def tezliklar(self, idlar):
        t = (self.tezlik(i) for i in idlar)
        return [v for v in t if v is not None]
