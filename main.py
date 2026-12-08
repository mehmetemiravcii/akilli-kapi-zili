import io
import os
from datetime import datetime, timedelta, timezone
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, Response
import edge_tts
import av

try:
    from google import genai
except Exception:
    genai = None

app = FastAPI()

TR_SAAT_DILIMI = timezone(timedelta(hours=3))

def simdiki_saat() -> str:
    return datetime.now(TR_SAAT_DILIMI).strftime("%H:%M")

def tft_metin_temizle(metin: str) -> str:
    ceviri = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return metin.translate(ceviri)

durum_verisi = {
    "id": 1,
    "saat": simdiki_saat(),
    "baslik": "SISTEM HAZIR",
    "metin": "Hos geldiniz! Zile basabilirsiniz.",
    "ses_var": False,
}

son_pcm_verisi = b""
olay_gecmisi = []

def kayit_ekle(tur: str, detay: str):
    olay_gecmisi.insert(0, f"[{simdiki_saat()}] {tur}: {detay}")
    del olay_gecmisi[15:]

async def metni_pcm_yap(metin: str) -> bytes:
    communicate = edge_tts.Communicate(metin, "tr-TR-AhmetNeural")
    mp3_buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_buf.write(chunk["data"])
    mp3_buf.seek(0)

    pcm_buf = io.BytesIO()
    with av.open(mp3_buf, format="mp3") as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                pcm_buf.write(resampled.to_ndarray().tobytes())
    return pcm_buf.getvalue()

def gemini_yanit_al(soru: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or genai is None:
        return f"Mesajiniz alindi: {soru}"
    try:
        client = genai.Client(api_key=api_key)
        yanit = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=(
                "Sen bir akilli kapi zili sesli asistanisin. "
                "Kapiya gelen misafire veya ev sahibine kisa, net ve nazik Turkce yanit ver (en fazla 2 cumle). "
                f"Mesaj: {soru}"
            ),
        )
        return (yanit.text or "").strip() or f"Mesajiniz alindi: {soru}"
    except Exception:
        return f"Mesajiniz iletildi: {soru}"

@app.get("/")
def ana_sayfa():
    return {"durum": "aktif", "mesaj": "Akilli Kapi Zili AI Beyni Hazir Kral!"}

@app.get("/durum")
def durum_getir():
    durum_verisi["saat"] = simdiki_saat()
    return durum_verisi

@app.post("/zil-cal")
def zil_cal():
    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["baslik"] = "ZILE BASILDI!"
    durum_verisi["metin"] = "Kapida biri var! Panelden yanit verebilirsiniz."
    durum_verisi["ses_var"] = False
    kayit_ekle("ZIL", "Kapida zile basildi")
    return {"ok": True, "id": durum_verisi["id"]}

@app.get("/ses-pcm")
def ses_pcm_getir():
    return Response(content=son_pcm_verisi, media_type="application/octet-stream")

@app.post("/anons")
async def anons_gonder(mesaj: str = Form(...)):
    global son_pcm_verisi
    temiz_mesaj = mesaj.strip()
    if not temiz_mesaj:
        return {"ok": False}

    pcm = await metni_pcm_yap(temiz_mesaj)
    son_pcm_verisi = pcm
    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["baslik"] = "EV SAHIBI MESAJI"
    durum_verisi["metin"] = tft_metin_temizle(temiz_mesaj)[:90]
    durum_verisi["ses_var"] = len(pcm) > 0
    kayit_ekle("ANONS", temiz_mesaj)
    return {"ok": True, "mesaj": temiz_mesaj}

@app.post("/metin-sor")
async def metin_sor(soru: str = Form(...)):
    global son_pcm_verisi
    temiz_soru = soru.strip()
    if not temiz_soru:
        return {"ok": False}

    cevap = gemini_yanit_al(temiz_soru)
    pcm = await metni_pcm_yap(cevap)
    son_pcm_verisi = pcm
    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["baslik"] = "AI ASISTAN"
    durum_verisi["metin"] = tft_metin_temizle(cevap)[:90]
    durum_verisi["ses_var"] = len(pcm) > 0
    kayit_ekle("AI", f"{temiz_soru} -> {cevap}")
    return {"ok": True, "cevap": cevap}

@app.get("/panel", response_class=HTMLResponse)
def panel_sayfasi():
    kayit_html = "".join(f"<li>{k}</li>" for k in olay_gecmisi) or "<li>Henuz kayit yok.</li>"
    return f"""
    <!DOCTYPE html>
    <html lang="tr">
    <head>
      <meta charset="UTF-8">
      <meta name="viewport" content="width=device-width, initial-scale=1.0">
      <title>Akilli Kapi Zili AI Panel</title>
      <style>
        body {{ font-family: Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 16px; }}
        .card {{ background: #1e293b; border-radius: 12px; padding: 16px; margin-bottom: 14px; border: 1px solid #334155; }}
        h2 {{ margin-top: 0; color: #38bdf8; font-size: 20px; }}
        h3 {{ margin-top: 0; color: #94a3b8; font-size: 15px; }}
        input[type=text] {{ width: 100%; box-sizing: border-box; padding: 12px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #fff; font-size: 15px; margin-bottom: 10px; }}
        button {{ width: 100%; padding: 12px; border: none; border-radius: 8px; font-size: 15px; font-weight: bold; cursor: pointer; margin-bottom: 8px; }}
        .btn-blue {{ background: #0284c7; color: #fff; }}
        .btn-green {{ background: #16a34a; color: #fff; }}
        .btn-gray {{ background: #334155; color: #e2e8f0; }}
        ul {{ padding-left: 18px; margin: 0; font-size: 14px; line-height: 1.6; }}
      </style>
    </head>
    <body>
      <div class="card">
        <h2>Akilli Kapi Zili Kontrol Paneli</h2>
        <div><b>Son Durum:</b> {durum_verisi['baslik']} ({durum_verisi['saat']})</div>
        <div style="color:#cbd5e1; margin-top:4px;">{durum_verisi['metin']}</div>
      </div>

      <div class="card">
        <h3>Hizli Sesli Anons Gonder</h3>
        <button class="btn-gray" onclick="gonder('/anons','mesaj','Hos geldiniz, hemen kapiyi aciyorum.')">Hos geldiniz, hemen kapiyi aciyorum</button>
        <button class="btn-gray" onclick="gonder('/anons','mesaj','Kargoyu kapinin onune birakabilirsiniz, tesekkurler.')">Kargoyu kapi onune birakin</button>
        <form onsubmit="event.preventDefault(); gonder('/anons','mesaj',this.mesaj.value); this.reset();">
          <input type="text" name="mesaj" placeholder="Kapiya sesli okunacak ozel mesaj yazin..." required>
          <button type="submit" class="btn-blue">Kapi Hoparlorunden Oku</button>
        </form>
      </div>

      <div class="card">
        <h3>Gemini AI Asistana Sor</h3>
        <form onsubmit="event.preventDefault(); gonder('/metin-sor','soru',this.soru.value); this.reset();">
          <input type="text" name="soru" placeholder="Ornek: Kargocuya ne soylemeliyim?" required>
          <button type="submit" class="btn-green">AI Yanitla ve Kapiya Gonder</button>
        </form>
      </div>

      <div class="card">
        <h3>Son Olay Kayitlari</h3>
        <ul>{kayit_html}</ul>
      </div>

      <script>
        async function gonder(url, alan, deger) {{
          const fd = new FormData();
          fd.append(alan, deger);
          await fetch(url, {{ method: 'POST', body: fd }});
          location.reload();
        }}
      </script>
    </body>
    </html>
    """
