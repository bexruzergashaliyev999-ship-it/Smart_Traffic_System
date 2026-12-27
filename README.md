# Aqlli chorraha va tirbandlik tahlilchisi

YOLO + ByteTrack bilan mashinalarni sanaydi, ARIMA + Random Forest bilan keyingi intervallar oqimini bashorat qiladi,
svetofor yashil vaqtini oqimga moslab (Webster usuli) hisoblaydi, navbat simulyatsiyasi bilan qat'iy rejimga solishtiradi
va hammasini Streamlit panelida ko'rsatib, PDF hisobot beradi.

## Taqdimot videosi
[Videoni ko'rish](docs/Aqlli_chorraha_taqdimot.mp4)

## O'rnatish (PyCharm terminali, `Smart_Traffic_System` papkasida)
    pip install -r requirements.txt

## Ishlatish
1. Videoni `videos/` papkasiga qo'ying.
2. `main.py` boshidagi `CHIZIQLAR` (va `ZONA`) ni videongizga moslang (kadrga nisbatan 0..1 koordinatalar).
   Har bir chiziq - bitta yo'nalish. Chiziqlar yo'lning chetigacha yetishi kerak.
3. Tahlil:  `python main.py --video videos/yangi.mp4 --interval 3`   (chiqish: `q`)
   - natija `data/traffic_data.csv` va `data/traffic.db` ga yoziladi, belgilangan kadrlar `results/` ga saqlanadi
   - `--etalon 25`: videoni o'zingiz sanab (masalan 25 ta) kiritsangiz, dastur sanash aniqligini foizda chiqaradi
   - `--skip 2` (tezroq, lekin kuzatuv yomonlashadi), `--imgsz`, `--conf`, `--model yolo11m.pt`, `--no-show`,
     `--saqlash-video results/out.mp4`, `--boshlanish "2026-12-25 08:00"`, `--zichlik-maks 40`
   - dastur boshida GPU bor-yo'qligi chiqadi (`Qurilma: ...`)
4. Panel:  `streamlit run dashboard.py`
   Video bo'lmasa, yon paneldagi "Demo ma'lumot yaratish" tugmasi 4 yo'nalishli chorraha uchun sun'iy ma'lumot yaratadi.

## Panel bo'limlari
Oqim, Tirbandlik, Bashorat, Svetofor (fazalar, navbat simulyatsiyasi, qat'iy va moslashuvchan reja solishtirmasi),
Hisobot (xulosalar, CSV va PDF yuklab olish), Video (tahlil, natija kadrlari, sanash aniqligi).

## Fayllar
| Fayl | Vazifasi |
|---|---|
| main.py | Video -> aniqlash -> sanash -> CSV/SQLite, natija kadrlari |
| detection.py, bytetrack_custom.yaml | YOLO (`models/best.pt` bo'lsa shuni, aks holda `yolo11s.pt`) va kuzatuv sozlamasi |
| tracking.py | Mashinalar yo'li va tezligi |
| vehicle_counter.py | Chiziqdan o'tishni sanash, zona zichligi |
| traffic_analysis.py | Tirbandlik indeksi/darajasi, CSV va SQLite |
| prediction.py | ARIMA + Random Forest bashorati va uning aniqligi |
| traffic_light.py | Fazalar, Webster yashil vaqti, navbat simulyatsiyasi |
| hisobot.py | Xulosa matni va PDF hisobot |
| dashboard.py | Streamlit paneli |
| generate_demo_data.py | Sinov uchun sun'iy ma'lumot |

## Cheklovlar (taqdimotda aytib o'ting)
- Aerial (yuqoridan) videolarda dastur ba'zi mashinalarni o'tkazib yuboradi, sonlar haqiqiydan biroz kam chiqadi.
  `--etalon` bilan aniqlikni o'lchang va natijani taqdimotga yozing.
- Bashorat uchun kamida 8 ta interval kerak; real prognoz uchun soatlab/kunlab ma'lumot kerak.
- Svetofor natijalari soddalashtirilgan simulyatsiya (tekis kelish, to'yinish oqimi 1800 mashina/soat) asosida taxminiy.
  Ularni haqiqiy chorrahada o'lchangan qiymatlar bilan sozlash kerak.
- Tirbandlik indeksi `--zichlik-maks` va `--tezlik-normal` ga bog'liq: o'z kamerangizga moslab sozlang.
