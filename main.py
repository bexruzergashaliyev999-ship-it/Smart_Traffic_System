"""Videodan mashinalarni aniqlaydi, kuzatadi, sanaydi va natijani data/ papkaga yozadi.

Ishga tushirish:  python main.py --video videos/yangi.mp4 --interval 3
Chiqish: 'q' tugmasi.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2

from detection import Detektor
from tracking import Kuzatuv, pastki_markaz
from vehicle_counter import Chiziq, Sanagich
from traffic_analysis import Tahlilchi, saqlash, tirbandlik_indeksi, daraja

# --- SOZLAMALAR: videongizga qarab o'zgartiring (koordinatalar kadrga nisbatan, 0..1) ---
# Har bir chiziq - bitta yo'nalish. tomon=None: ikki tomonlama; +1/-1: faqat bir tomonga o'tganlar
# (chap->o'ng chizilgan gorizontal chiziqda +1 = pastga, -1 = tepaga harakat).
CHIZIQLAR = [
    Chiziq("Chap qatnov", (0.06, 0.68), (0.48, 0.68), tomon=-1),
    Chiziq("O'ng qatnov", (0.56, 0.68), (0.90, 0.68), tomon=-1),
]
ZONA = [(0.0, 0.45), (1.0, 0.45), (1.0, 1.0), (0.0, 1.0)]
   # zichlik hisoblanadigan hudud. None = butun kadr
RANGLAR = {"Bo'sh": (0, 160, 0), "O'rtacha": (0, 200, 220), "Zich": (0, 140, 255), "Tirband": (0, 0, 230)}
SURAT_SONI = 6   # results/ papkaga saqlanadigan belgilangan kadrlar soni


def parametrlar():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="videos/traffic.mp4")
    p.add_argument("--model", default=None, help="Standart: models/best.pt bo'lsa shu, aks holda yolo11s.pt")
    p.add_argument("--interval", type=int, default=60, help="Ma'lumot yozish oralig'i (video soniyasida)")
    p.add_argument("--skip", type=int, default=1, help="Har N-kadrdan bittasini ishlaydi (1 = eng aniq)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--zichlik-maks", type=float, default=40, help="Zonada shuncha mashina bo'lsa, zichlik 'to'la' hisoblanadi")
    p.add_argument("--tezlik-normal", type=float, default=0.15)
    p.add_argument("--etalon", type=int, default=None, help="Qo'lda sanalgan jami mashina soni: dastur aniqligini hisoblaydi")
    p.add_argument("--boshlanish", default=None, help="Video boshlangan vaqt: 'YYYY-MM-DD HH:MM' (standart: hozir)")
    p.add_argument("--no-show", action="store_true", help="Oynani ko'rsatmaslik")
    p.add_argument("--saqlash-video", default=None, help="Belgilangan videoni shu faylga yozish")
    p.add_argument("--csv", default="data/traffic_data.csv")
    p.add_argument("--db", default="data/traffic.db")
    return p.parse_args()


def qurilma_nomi():
    try:
        import torch
        if torch.cuda.is_available():
            return f"GPU ({torch.cuda.get_device_name(0)})"
    except Exception:
        pass
    return "protsessor (CPU), GPU topilmadi: tahlil sekinroq bo'ladi"


def chiz(kadr, obyektlar, sanagich, zonadagi, indeks_hozir):
    for o in obyektlar:
        x1, y1, x2, y2 = map(int, o.quti)
        cv2.rectangle(kadr, (x1, y1), (x2, y2), (255, 160, 0), 2)
        cv2.putText(kadr, f"{o.sinf} #{o.id}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 1)
    for c in sanagich.chiziqlar:
        cv2.line(kadr, tuple(map(int, c.a)), tuple(map(int, c.b)), (0, 255, 255), 2)
        cv2.putText(kadr, f"{c.nom}: {sum(sanagich.sana[c.nom].values())}",
                    (int(c.a[0]) + 5, int(c.a[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    d = daraja(indeks_hozir)
    cv2.putText(kadr, f"Zonada: {zonadagi}   Daraja: {d}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, RANGLAR[d], 2)


def main():
    a = parametrlar()
    if not Path(a.video).exists():
        raise SystemExit(f"Video topilmadi: {a.video}")
    print("Qurilma:", qurilma_nomi())

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    KICHRAYT = W > 1280          # 4K/Full HD videoni 1280 piksel enigacha kichraytiramiz (tezroq va oyna sig'adi)
    if KICHRAYT:
        H, W = int(H * 1280 / W), 1280
    jami_kadr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    surat_har = max(1, jami_kadr // a.skip // (SURAT_SONI + 1)) if jami_kadr else 100

    detektor = Detektor(a.model, a.conf, a.imgsz)
    kuzatuv = Kuzatuv(fps, H)
    sanagich = Sanagich(CHIZIQLAR, (W, H), ZONA)
    boshlanish = datetime.strptime(a.boshlanish, "%Y-%m-%d %H:%M") if a.boshlanish else None
    tahlil = Tahlilchi([c.nom for c in CHIZIQLAR], a.interval, boshlanish, a.zichlik_maks, a.tezlik_normal)

    Path("results").mkdir(exist_ok=True)
    for eski in Path("results").glob("kadr_*.jpg"):
        eski.unlink()
    suratlar = 0

    yozuvchi = None
    if a.saqlash_video:
        yozuvchi = cv2.VideoWriter(a.saqlash_video, cv2.VideoWriter_fourcc(*"mp4v"), fps / a.skip, (W, H))

    kadr_no, ishlangan, vaqt_sek = 0, 0, 0.0
    while True:
        ok, kadr = cap.read()
        if not ok:
            break
        kadr_no += 1
        if kadr_no % a.skip:
            continue
        if KICHRAYT:
            kadr = cv2.resize(kadr, (W, H))
        vaqt_sek = kadr_no / fps
        ishlangan += 1

        obyektlar = detektor.aniqla(kadr)
        harakat = kuzatuv.yangila(obyektlar, kadr_no)
        zonadagilar = []
        for o in obyektlar:
            nuqta = pastki_markaz(o.quti)
            sanagich.yangila(o.id, o.sinf, nuqta)
            if sanagich.zonada(nuqta):
                zonadagilar.append(o.id)
        tezliklar = kuzatuv.tezliklar(zonadagilar)
        tahlil.kadr(vaqt_sek, sanagich, len(zonadagilar), tezliklar)

        surat_vaqti = suratlar < SURAT_SONI and ishlangan % surat_har == 0
        if not a.no_show or yozuvchi or surat_vaqti:
            t = sum(tezliklar) / len(tezliklar) if tezliklar else a.tezlik_normal
            chiz(kadr, obyektlar, sanagich, len(zonadagilar),
                 tirbandlik_indeksi(len(zonadagilar), t, a.zichlik_maks, a.tezlik_normal))
            if surat_vaqti:
                suratlar += 1
                cv2.imwrite(f"results/kadr_{suratlar}.jpg", kadr)
            if yozuvchi:
                yozuvchi.write(kadr)
            if not a.no_show:
                cv2.imshow("Aqlli chorraha", kadr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release()
    if yozuvchi:
        yozuvchi.release()
    cv2.destroyAllWindows()

    tahlil.yakunla(vaqt_sek, sanagich)
    df = tahlil.dataframe()
    chiziq_jami = sanagich.chiziq_jami()
    jami = sum(chiziq_jami.values())
    xulosa = {"video": Path(a.video).name, "jami": jami, "chiziqlar": chiziq_jami,
              "sinflar": dict(sanagich.sinf_jami()), "etalon": a.etalon, "aniqlik": None,
              "davomiylik_sek": round(vaqt_sek, 1)}
    print("Chiziqlardan o'tgan:", chiziq_jami, "| Jami:", jami)
    print("Turlari:", xulosa["sinflar"])
    if a.etalon:
        xulosa["aniqlik"] = round(max(0.0, 1 - abs(jami - a.etalon) / a.etalon), 3)
        print(f"Qo'lda sanalgan: {a.etalon}, dastur: {jami}, sanash aniqligi: {xulosa['aniqlik']:.0%}")
    Path("results/oxirgi_tahlil.json").write_text(json.dumps(xulosa, ensure_ascii=False, indent=1), encoding="utf-8")

    if df.empty:
        print(f"Video juda qisqa: bitta ham to'liq interval ({a.interval} soniya) yig'ilmadi. --interval ni kamaytiring.")
        return
    saqlash(df, a.csv, a.db)
    print(f"{len(df)} ta interval yozildi ({a.csv}, {a.db}).")
    print(df[["vaqt", "jami", "zichlik", "daraja"]].to_string(index=False))


if __name__ == "__main__":
    main()
