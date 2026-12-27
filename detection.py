"""YOLO orqali mashinalarni aniqlaydi (ByteTrack bilan birga ID ham beradi)."""
from dataclasses import dataclass
from pathlib import Path

TRACKER = Path(__file__).with_name("bytetrack_custom.yaml")

# YOLO sinf nomi -> loyihadagi nom
SINF_NOMLARI = {
    "car": "mashina",
    "motorcycle": "mototsikl",
    "motorbike": "mototsikl",
    "bus": "avtobus",
    "truck": "yuk_mashina",
}


@dataclass
class Obyekt:
    id: int
    quti: tuple      # (x1, y1, x2, y2) piksellarda
    sinf: str        # mashina / avtobus / yuk_mashina / mototsikl


class Detektor:
    def __init__(self, model_yoli=None, conf=0.25, imgsz=1280):
        from ultralytics import YOLO   # ichkarida import: boshqa modullar YOLO'siz ham ishlaydi

        if model_yoli is None:
            maxsus = Path("models/best.pt")
            model_yoli = str(maxsus) if maxsus.exists() else "yolo11s.pt"  # yo'q bo'lsa o'zi yuklab oladi
        self.model = YOLO(model_yoli)
        self.conf = conf
        self.imgsz = imgsz
        # modeldagi sinflardan faqat transport vositalarini olamiz
        self.sinf_idlari = [i for i, n in self.model.names.items() if n.lower() in SINF_NOMLARI]
        if not self.sinf_idlari:
            raise ValueError("Modelda mashina/avtobus/yuk mashina/mototsikl sinflari topilmadi.")

    def aniqla(self, kadr):
        """Bitta kadrni YOLO + ByteTrack orqali ishlaydi, Obyekt ro'yxatini qaytaradi."""
        natija = self.model.track(
            kadr, persist=True, tracker=str(TRACKER) if TRACKER.exists() else "bytetrack.yaml",
            classes=self.sinf_idlari, conf=self.conf, imgsz=self.imgsz, verbose=False,
        )[0]
        if natija.boxes is None or natija.boxes.id is None:
            return []
        qutilar = natija.boxes.xyxy.cpu().numpy()
        idlar = natija.boxes.id.cpu().numpy().astype(int)
        sinflar = natija.boxes.cls.cpu().numpy().astype(int)
        return [
            Obyekt(int(i), tuple(float(v) for v in q), SINF_NOMLARI[self.model.names[c].lower()])
            for q, i, c in zip(qutilar, idlar, sinflar)
        ]
