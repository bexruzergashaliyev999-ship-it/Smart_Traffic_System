"""Avtomatik xulosa va PDF hisobot (qo'shimcha kutubxona kerak emas, faqat matplotlib)."""
import io
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from traffic_analysis import DARAJALAR, SINFLAR

RANG = {"Bo'sh": "#2e9e4f", "O'rtacha": "#e6c229", "Zich": "#f08a24", "Tirband": "#d63b3b"}


def xulosa(df):
    """Ma'lumotdan asosiy xulosalar ro'yxati (matn)."""
    n = len(df)
    qadam = int(df["vaqt"].diff().median().total_seconds()) if n > 1 else 0
    eng = df.loc[df["jami"].idxmax()]
    sat = []
    sat.append(f"Davr: {df['vaqt'].min():%d.%m.%Y %H:%M:%S} - {df['vaqt'].max():%d.%m.%Y %H:%M:%S}, "
               f"{n} ta interval (har biri {qadam} s).")
    sat.append(f"Jami {int(df['jami'].sum()):,} ta mashina sanalgan; interval uchun o'rtacha {df['jami'].mean():.1f}.")
    sat.append(f"Eng gavjum interval: {eng['vaqt']:%d.%m %H:%M:%S} ({int(eng['jami'])} mashina).")
    sinf = df[SINFLAR].sum()
    if sinf.sum() > 0:
        sat.append("Transport tarkibi: " + ", ".join(f"{k} {v / sinf.sum():.0%}" for k, v in sinf.items() if v > 0) + ".")
    yon = [c for c in df.columns if c.startswith("yonalish_")]
    if len(yon) > 1 and df["jami"].sum() > 0:
        sat.append("Yo'nalishlar ulushi: " + ", ".join(
            f"{c.split('_')[1]}-yo'nalish {df[c].sum() / df['jami'].sum():.0%}" for c in yon) + ".")
    d = df["daraja"].value_counts(normalize=True)
    sat.append("Tirbandlik darajasi: " + ", ".join(f"{k} {d.get(k, 0):.0%}" for k in DARAJALAR) + ".")
    sat.append(f"O'rtacha zichlik {df['zichlik'].mean():.1f} mashina, tirbandlik indeksi {df['tirbandlik_indeksi'].mean():.2f}.")
    return sat


def _grafiklar(df, ax1, ax2, ax3):
    ax1.plot(df["vaqt"], df["jami"], lw=0.9, color="#3b5bdb")
    ax1.set_title("Transport oqimi"); ax1.set_ylabel("Mashina / interval")
    for lo, hi, d in zip([0, .25, .5, .75], [.25, .5, .75, 1], DARAJALAR):
        ax2.axhspan(lo, hi, color=RANG[d], alpha=0.12)
    ax2.plot(df["vaqt"], df["tirbandlik_indeksi"], lw=0.9, color="#222")
    ax2.set_ylim(0, 1); ax2.set_title("Tirbandlik indeksi")
    s = df[SINFLAR].sum()
    ax3.bar(s.index, s.values, color="#3b5bdb"); ax3.set_title("Transport turlari")
    for ax in (ax1, ax2):
        ax.tick_params(axis="x", labelrotation=20, labelsize=7)
        ax.grid(alpha=0.25)


def pdf_hisobot(df, jadval=None, reja=None, metrikalar=None, sarlavha="Aqlli chorraha: tirbandlik hisoboti"):
    """PDF baytlarini qaytaradi.  jadval: bashorat DataFrame, reja: svetofor jadvali DataFrame,
    metrikalar: {nom: qiymat} (masalan kutish vaqtlari)."""
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # 1-sahifa: xulosa
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.93, sarlavha, fontsize=18, weight="bold")
        y = 0.88
        for qator in xulosa(df):
            for i, q in enumerate(textwrap.wrap(qator, 85)):
                fig.text(0.08, y, ("• " if i == 0 else "   ") + q, fontsize=10)
                y -= 0.025
            y -= 0.01
        pdf.savefig(fig); plt.close(fig)

        # 2-sahifa: grafiklar
        fig, axs = plt.subplots(3, 1, figsize=(8.27, 11.69))
        _grafiklar(df, *axs)
        fig.tight_layout(pad=3)
        pdf.savefig(fig); plt.close(fig)

        # 3-sahifa: bashorat va svetofor
        if jadval is not None or reja is not None:
            fig = plt.figure(figsize=(8.27, 11.69))
            if jadval is not None:
                ax = fig.add_axes([0.1, 0.62, 0.82, 0.3])
                tarix = df.set_index("vaqt")["jami"].iloc[-max(24, len(jadval) * 4):]
                ax.plot(tarix.index, tarix.values, color="#222", label="Haqiqiy")
                ax.plot(jadval["vaqt"], jadval["ansambl"], lw=2.5, color="#d63b3b", label="Bashorat (ansambl)")
                ax.legend(); ax.set_title("Keyingi intervallar bashorati"); ax.grid(alpha=0.25)
                ax.tick_params(axis="x", labelrotation=20, labelsize=7)
            y = 0.55
            if reja is not None:
                fig.text(0.08, y, "Svetofor rejasi", fontsize=13, weight="bold"); y -= 0.03
                for qator in reja.to_string(index=False).split("\n"):
                    fig.text(0.08, y, qator, fontsize=8, family="monospace"); y -= 0.02
                y -= 0.02
            for k, v in (metrikalar or {}).items():
                fig.text(0.08, y, f"{k}: {v}", fontsize=10); y -= 0.025
            fig.text(0.08, 0.04, "Kutish vaqti soddalashtirilgan navbat simulyatsiyasi bilan taxminiy hisoblangan.",
                     fontsize=8, style="italic")
            pdf.savefig(fig); plt.close(fig)
    return buf.getvalue()
