"""Streamlit boshqaruv paneli.  Ishga tushirish:  streamlit run dashboard.py"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from generate_demo_data import yarat
from hisobot import pdf_hisobot, xulosa
from prediction import bashorat as _bashorat, daraja_bashorat, yonalish_bashorat as _yonalish
from traffic_analysis import DARAJALAR, SINFLAR, oqish, saqlash
from traffic_light import (Sozlama, Svetofor, faza_oqimlari, moslashuvchan_yashil,
                           qat_iy_yashil, simulyatsiya)

st.set_page_config(page_title="Aqlli chorraha", page_icon="🚦", layout="wide")
st.title("🚦 Aqlli chorraha va tirbandlik tahlilchisi")

RANG = {"Bo'sh": "#2e9e4f", "O'rtacha": "#e6c229", "Zich": "#f08a24", "Tirband": "#d63b3b"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "figure.dpi": 110})

# ---------------- Yon panel ----------------
sb = st.sidebar
sb.header("Ma'lumot")
HAQIQIY_CSV = "data/traffic_data.csv"


def demo_yarat():
    saqlash(yarat(), "data/demo_data.csv", "data/demo.db")
    st.session_state["csv_yoli"] = "data/demo_data.csv"


csv_yoli = sb.text_input("CSV fayl", HAQIQIY_CSV, key="csv_yoli")
sb.button("Demo ma'lumot yaratish (14 kun, 4 yo'nalish)", on_click=demo_yarat,
          help="Sun'iy ma'lumot data/demo_data.csv ga yoziladi, haqiqiy ma'lumotga aralashmaydi")

sb.header("Bashorat")
qadam = sb.slider("Necha interval oldinga", 1, 24, 6)

sb.header("Svetofor")
s = Sozlama(
    min_yashil=sb.number_input("Eng kam yashil (s)", 5, 60, 10),
    max_yashil=sb.number_input("Eng ko'p yashil (s)", 20, 180, 60),
    sariq=sb.number_input("Sariq (s)", 1, 10, 3),
    hammasi_qizil=sb.number_input("Hammasi qizil (s)", 0, 10, 2),
    sikl_min=sb.number_input("Eng qisqa sikl (s)", 20, 120, 40),
    sikl_max=sb.number_input("Eng uzun sikl (s)", 40, 300, 120),
    to_yinish=sb.number_input("To'yinish oqimi (mashina/soat, bir yo'nalish)", 600, 3600, 1800) / 3600,
)

bashorat = st.cache_data(show_spinner="Bashorat hisoblanmoqda...")(_bashorat)
yonalish_bashorat = st.cache_data(show_spinner="Yo'nalishlar bashorati hisoblanmoqda...")(_yonalish)

if not Path(csv_yoli).exists():
    st.info("Ma'lumot topilmadi. Yon paneldan demo ma'lumot yarating yoki 'Video' bo'limida video tahlil qiling.")
    df = None
else:
    df = oqish(csv_yoli)

tab_oqim, tab_tirb, tab_bash, tab_svet, tab_hisobot, tab_video = st.tabs(
    ["📈 Oqim", "🚧 Tirbandlik", "🔮 Bashorat", "🚦 Svetofor", "📄 Hisobot", "🎥 Video"])

# ---------------- Video tahlil ----------------
with tab_video:
    st.write(f"Yo'l videosini YOLO + ByteTrack bilan tahlil qiladi va natijani `{HAQIQIY_CSV}` ga qo'shadi.")
    yuklangan = st.file_uploader("Video yuklash", type=["mp4", "avi", "mov"])
    video_yoli = st.text_input("yoki fayl yo'li", "videos/traffic.mp4")
    c1, c2, c3 = st.columns(3)
    interval = c1.number_input("Interval (video soniyasida)", 2, 600, 10)
    skip = c2.number_input("Har N-kadr (1 = eng aniq)", 1, 10, 1)
    etalon = c3.number_input("Qo'lda sanalgan mashinalar (ixtiyoriy)", 0, 100000, 0,
                             help="Videoni o'zingiz sanab kiritsangiz, dastur sanash aniqligini hisoblaydi")
    if st.button("Tahlilni boshlash"):
        if yuklangan:
            Path("videos").mkdir(exist_ok=True)
            video_yoli = f"videos/{yuklangan.name}"
            Path(video_yoli).write_bytes(yuklangan.getbuffer())
        buyruq = [sys.executable, "main.py", "--video", video_yoli, "--no-show",
                  "--interval", str(interval), "--skip", str(skip), "--csv", HAQIQIY_CSV]
        if etalon:
            buyruq += ["--etalon", str(etalon)]
        with st.spinner("Video tahlil qilinmoqda..."):
            r = subprocess.run(buyruq, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        st.code((r.stdout or "") + (r.stderr or "") or "Chiqish yo'q")
        if r.returncode == 0:
            st.success(f"Tayyor. Yon paneldagi CSV yo'lini `{HAQIQIY_CSV}` ga o'zgartirib, natijani ko'ring.")

    natija_json = Path("results/oxirgi_tahlil.json")
    if natija_json.exists():
        n = json.loads(natija_json.read_text(encoding="utf-8"))
        st.subheader(f"Oxirgi tahlil: {n['video']}")
        m = st.columns(3)
        m[0].metric("Chiziqlardan o'tgan mashina", n["jami"])
        m[1].metric("Video davomiyligi", f"{n['davomiylik_sek']} s")
        m[2].metric("Sanash aniqligi", f"{n['aniqlik']:.0%}" if n.get("aniqlik") is not None else "etalon kiritilmagan")
        kadrlar = sorted(Path("results").glob("kadr_*.jpg"))
        if kadrlar:
            cols = st.columns(3)
            for i, k in enumerate(kadrlar):
                cols[i % 3].image(str(k), caption=k.name, width="stretch")

if df is None:
    st.stop()

yonalishlar = [c for c in df.columns if c.startswith("yonalish_")]
interval_sek = max(1, int(df["vaqt"].diff().median().total_seconds())) if len(df) > 1 else 60
jadval = reja = metrikalar = None

# ---------------- Ko'rsatkichlar ----------------
k = st.columns(4)
k[0].metric("Jami mashina", f"{int(df['jami'].sum()):,}")
k[1].metric("Eng gavjum vaqt", df.loc[df["jami"].idxmax(), "vaqt"].strftime("%d.%m %H:%M"))
k[2].metric("O'rtacha tirbandlik indeksi", f"{df['tirbandlik_indeksi'].mean():.2f}")
k[3].metric("Oxirgi daraja", df["daraja"].iloc[-1])

# ---------------- Oqim ----------------
with tab_oqim:
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(df["vaqt"], df["jami"], lw=0.8, color="#3b5bdb")
    ax.set_ylabel(f"Mashina / {interval_sek} s")
    ax.set_title("Transport oqimi")
    st.pyplot(fig)

    a, b = st.columns(2)
    soat = df.assign(soat=df["vaqt"].dt.hour).groupby("soat")[SINFLAR].mean()
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    soat.plot.bar(stacked=True, ax=ax, width=0.85)
    ax.set_xlabel("Soat"); ax.set_ylabel("O'rtacha mashina"); ax.set_title("Soat va transport turi")
    a.pyplot(fig)

    if len(yonalishlar) > 1:
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        if df["vaqt"].dt.date.nunique() > 1:
            d = df.assign(soat=df["vaqt"].dt.hour).groupby("soat")[yonalishlar].mean()
            ax.set_xlabel("Soat")
        else:
            d = df.set_index("vaqt")[yonalishlar]
        for c in yonalishlar:
            ax.plot(d.index, d[c], label=f"{c.split('_')[1]}-yo'nalish")
        ax.legend(fontsize=7); ax.set_title("Yo'nalishlar bo'yicha oqim")
        b.pyplot(fig)

    if df["vaqt"].dt.date.nunique() > 1:
        h = df.assign(soat=df["vaqt"].dt.hour, kun=df["vaqt"].dt.dayofweek).pivot_table(
            index="kun", columns="soat", values="jami", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(11, 3))
        im = ax.imshow(h.values, aspect="auto", cmap="YlOrRd")
        kunlar = ["Du", "Se", "Ch", "Pa", "Ju", "Sh", "Ya"]
        ax.set_yticks(range(len(h.index)), [kunlar[i] for i in h.index])
        ax.set_xticks(range(len(h.columns)), h.columns, fontsize=7)
        ax.set_title("Hafta kuni va soat bo'yicha o'rtacha oqim"); ax.grid(False)
        fig.colorbar(im, ax=ax)
        st.pyplot(fig)

# ---------------- Tirbandlik ----------------
with tab_tirb:
    fig, ax = plt.subplots(figsize=(11, 3.5))
    for lo, hi, d in zip([0, .25, .5, .75], [.25, .5, .75, 1], DARAJALAR):
        ax.axhspan(lo, hi, color=RANG[d], alpha=0.12)
    ax.plot(df["vaqt"], df["tirbandlik_indeksi"], lw=0.8, color="#222")
    ax.set_ylim(0, 1); ax.set_ylabel("Tirbandlik indeksi"); ax.set_title("Tirbandlik darajasi")
    st.pyplot(fig)
    sonlar = df["daraja"].value_counts().reindex(DARAJALAR).fillna(0)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(sonlar.index, sonlar.values, color=[RANG[d] for d in sonlar.index])
    ax.set_title("Darajalar bo'yicha intervallar soni")
    st.pyplot(fig)

# ---------------- Bashorat ----------------
with tab_bash:
    try:
        jadval, xato, ogoh = bashorat(df, qadam)
    except ValueError as e:
        st.warning(str(e))
        jadval = None
    if jadval is not None:
        if ogoh:
            st.warning(ogoh)
        tarix = df.set_index("vaqt")["jami"].iloc[-max(24, qadam * 4):]
        fig, ax = plt.subplots(figsize=(11, 3.8))
        ax.plot(tarix.index, tarix.values, color="#222", label="Haqiqiy")
        ax.plot(jadval["vaqt"], jadval["arima"], "--", color="#3b5bdb", label="ARIMA")
        ax.plot(jadval["vaqt"], jadval["random_forest"], "--", color="#2e9e4f", label="Random Forest")
        ax.plot(jadval["vaqt"], jadval["ansambl"], lw=2.5, color="#d63b3b", label="Ansambl")
        ax.legend(); ax.set_ylabel(f"Mashina / {interval_sek} s"); ax.set_title("Keyingi intervallar bashorati")
        st.pyplot(fig)

        jadval["kutilayotgan_daraja"] = [daraja_bashorat(v, df["jami"]) for v in jadval["ansambl"]]
        c1, c2 = st.columns([3, 2])
        c1.dataframe(jadval.round(1), hide_index=True, width="stretch")
        if xato:
            c2.write("**Modellar xatosi** (oxirgi 20% da, o'rtacha MAE, kichigi yaxshi)")
            c2.dataframe(pd.Series(xato, name="MAE").to_frame(), width="stretch")

# ---------------- Svetofor ----------------
with tab_svet:
    n = len(yonalishlar)
    nomlar = [f"{i + 1}-yo'nalish" for i in range(n)]
    variantlar = {"Har yo'nalish alohida faza": [[i] for i in range(n)]}
    if n >= 4 and n % 2 == 0:
        h = n // 2
        guruh = [[i, i + h] for i in range(h)]
        variantlar["Qarama-qarshi yo'nalishlar birga: " + " | ".join("+".join(str(i + 1) for i in f) for f in guruh)] = guruh
    tanlov = st.radio("Fazalar", list(variantlar), horizontal=True, index=len(variantlar) - 1)
    fazalar = variantlar[tanlov]

    bash = None
    try:
        bash = yonalish_bashorat(df, qadam)
        k_int = st.slider("Qaysi bashorat intervali uchun reja", 1, qadam, 1) if qadam > 1 else 1
        oqimlar = [float(bash[y][k_int - 1]) for y in yonalishlar]
        manba = f"bashorat qilingan {k_int}-interval"
    except ValueError:
        oqimlar = [float(df[y].tail(5).mean()) for y in yonalishlar]
        manba = "oxirgi 5 interval o'rtachasi (bashorat uchun ma'lumot kam)"

    faza_q = faza_oqimlari(oqimlar, fazalar)
    mos = moslashuvchan_yashil(faza_q, interval_sek, s)
    qat = qat_iy_yashil(len(fazalar))
    Y = sum(q / interval_sek / s.to_yinish for q in faza_q)
    if Y >= 0.9:
        st.warning("Oqim chorraha sig'imiga yaqin yoki undan oshgan: navbat to'xtovsiz o'sadi. "
                   "Yashil vaqt bilan buni to'liq hal qilib bo'lmaydi.")
    navbat_m, kutish_m = simulyatsiya(mos, fazalar, oqimlar, interval_sek, s)
    navbat_q, kutish_q = simulyatsiya(qat, fazalar, oqimlar, interval_sek, s)
    svet = Svetofor(mos, fazalar, nomlar, s)
    svet_q = Svetofor(qat, fazalar, nomlar, s)

    st.caption(f"Kutilayotgan oqim manbai: {manba}")
    reja = pd.DataFrame({
        "Faza": [f"{p + 1}-faza" for p in range(len(fazalar))],
        "Yo'nalishlar": [" + ".join(str(i + 1) for i in f) for f in fazalar],
        "Kutilayotgan oqim": np.round(faza_q, 1),
        "Qat'iy yashil (s)": qat,
        "Moslashuvchan yashil (s)": mos,
    })
    st.dataframe(reja, hide_index=True, width="stretch")

    m = st.columns(3)
    m[0].metric("Sikl uzunligi", f"{svet.sikl} s", f"{svet.sikl - svet_q.sikl:+d} s (qat'iyga nisbatan)")
    m[1].metric("O'rtacha kutish: qat'iy", f"{kutish_q:.1f} s")
    m[2].metric("O'rtacha kutish: moslashuvchan", f"{kutish_m:.1f} s",
                f"{(kutish_m - kutish_q) / kutish_q * 100:+.0f}%" if kutish_q else None, delta_color="inverse")
    metrikalar = {"O'rtacha kutish (qat'iy rejim)": f"{kutish_q:.1f} s",
                  "O'rtacha kutish (moslashuvchan rejim)": f"{kutish_m:.1f} s",
                  "Eng uzun navbat (qat'iy / moslashuvchan)": f"{navbat_q.sum(1).max():.0f} / {navbat_m.sum(1).max():.0f} mashina"}

    fig, ax = plt.subplots(figsize=(11, 3.2))
    T = 900
    ax.plot(navbat_q.sum(1)[:T], color="#d63b3b", label="Qat'iy rejim")
    ax.plot(navbat_m.sum(1)[:T], color="#2e9e4f", label="Moslashuvchan rejim")
    ax.set_xlabel("Soniya"); ax.set_ylabel("Navbatdagi mashinalar (jami)")
    ax.set_title("Navbat simulyatsiyasi (birinchi 15 daqiqa)"); ax.legend()
    st.pyplot(fig)
    st.caption("Kutish vaqti soddalashtirilgan simulyatsiya (tekis kelish, to'yinish tezligida ketish) bilan taxminiy hisoblangan. "
               "To'yinish oqimini yon paneldan o'z chorrahangizga moslab sozlang.")

    if bash is not None and qadam > 1:
        gor = pd.DataFrame(
            [moslashuvchan_yashil(faza_oqimlari([float(bash[y][j]) for y in yonalishlar], fazalar), interval_sek, s)
             for j in range(qadam)],
            columns=[f"{p + 1}-faza" for p in range(len(fazalar))])
        fig, ax = plt.subplots(figsize=(11, 3))
        for c in gor.columns:
            ax.plot(range(1, qadam + 1), gor[c], marker="o", label=c)
        ax.set_xlabel("Bashorat intervali"); ax.set_ylabel("Yashil vaqt (s)")
        ax.set_title("Kutilayotgan oqimga qarab yashil vaqt qanday o'zgaradi"); ax.legend()
        st.pyplot(fig)

    tezlik = st.slider("Simulyatsiya tezligi (x)", 1, 10, 5)
    if st.button("Simulyatsiyani ishga tushirish (moslashuvchan rejim)"):
        joy = st.empty()
        RNG = {"qizil": "#d63b3b", "sariq": "#e6c229", "yashil": "#2e9e4f"}
        off = (600 // svet.sikl + 1) * svet.sikl       # barqaror holatdagi siklni ko'rsatamiz
        for t in range(svet.sikl):
            qismlar = []
            for i, h in enumerate(svet.holat(off + t)):
                chiroq = "".join(
                    f"<span style='display:inline-block;width:34px;height:34px;border-radius:50%;margin:3px;"
                    f"background:{RNG[r] if r == h['rang'] else '#444'}'></span>" for r in ("qizil", "sariq", "yashil"))
                qismlar.append(f"<div style='text-align:center;background:#1b1b1b;border-radius:12px;padding:12px;"
                               f"color:#fff;min-width:150px'><b>{h['nom']}</b><br>{chiroq}<br>{h['qolgan']} s"
                               f"<br>navbat: {navbat_m[off + t, i]:.0f} mashina</div>")
            joy.markdown(f"<div style='display:flex;gap:14px;flex-wrap:wrap'>{''.join(qismlar)}</div>"
                         f"<p>Sikl: {t + 1}/{svet.sikl} s</p>", unsafe_allow_html=True)
            time.sleep(1 / tezlik)

# ---------------- Hisobot ----------------
with tab_hisobot:
    st.subheader("Asosiy xulosalar")
    for q in xulosa(df):
        st.markdown(f"- {q}")
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Ma'lumotni CSV sifatida yuklab olish", df.to_csv(index=False).encode("utf-8"),
                       "traffic_data.csv", "text/csv")
    if c2.button("PDF hisobot tayyorlash"):
        st.session_state["pdf"] = pdf_hisobot(df, jadval, reja, metrikalar)
    if "pdf" in st.session_state:
        c2.download_button("⬇ PDF hisobotni yuklab olish", st.session_state["pdf"], "hisobot.pdf", "application/pdf")
