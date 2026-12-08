import io
import os
import wave
from datetime import datetime, timedelta, timezone
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, Response
import edge_tts

try:
    from gtts import gTTS
except Exception:
    gTTS = None

try:
    import miniaudio
except Exception:
    miniaudio = None

try:
    import av
except Exception:
    av = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None

app = FastAPI(title="Sentio - Arkadas Robot & Ev Koruyucusu")

TR_SAAT_DILIMI = timezone(timedelta(hours=3))

def simdiki_saat() -> str:
    return datetime.now(TR_SAAT_DILIMI).strftime("%H:%M")

def tft_metin_temizle(metin: str) -> str:
    ceviri = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return metin.translate(ceviri)

durum_verisi = {
    "id": 1,
    "saat": simdiki_saat(),
    "tur": "HAZIR",
    "ifade": "NORMAL",
    "baslik": "SENTIO UYANIK VE HAZIR",
    "metin": "BOOT basili tut: Sesli sohbet",
    "ses_var": False,
    "zil_aktif": False,
    "acil_aktif": False,
    "tts_bilgi": "Hazir",
}

son_pcm_verisi = b""
olay_gecmisi = []
SECILI_MODEL = None

def kayit_ekle(tur: str, detay: str):
    olay_gecmisi.insert(0, {"saat": simdiki_saat(), "tur": tur, "detay": detay})
    del olay_gecmisi[25:]

def wav_standartlastir(wav_veri: bytes) -> bytes:
    if len(wav_veri) <= 44:
        return b""
    ham_pcm = wav_veri[44:]
    if len(ham_pcm) % 2 == 1:
        ham_pcm = ham_pcm[:-1]
    if len(ham_pcm) < 3200:
        return b""
    cikti = io.BytesIO()
    with wave.open(cikti, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(ham_pcm)
    return cikti.getvalue()

def gtts_senkron_mp3(metin: str, tld_alan: str) -> bytes:
    buf = io.BytesIO()
    tts = gTTS(text=metin, lang="tr", tld=tld_alan)
    tts.write_to_fp(buf)
    return buf.getvalue()

async def metni_pcm_yap(metin: str) -> bytes:
    hatalar = []
    mp3_veri = b""

    try:
        mp3_buf = io.BytesIO()
        communicate = edge_tts.Communicate(metin, "tr-TR-AhmetNeural")
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_buf.write(chunk["data"])
        mp3_veri = mp3_buf.getvalue()
    except Exception as e:
        hatalar.append(f"edge:{type(e).__name__}")

    if not mp3_veri and gTTS is not None:
        for tld_alan in ("com.tr", "com"):
            try:
                mp3_veri = gtts_senkron_mp3(metin, tld_alan)
                if mp3_veri:
                    break
            except Exception as e:
                hatalar.append(f"gtts-{tld_alan}:{type(e).__name__}")

    if not mp3_veri:
        durum_verisi["tts_bilgi"] = "TTS Uretim Hatasi: " + ", ".join(hatalar)
        return b""

    if miniaudio is not None:
        try:
            decoded = miniaudio.decode(
                mp3_veri,
                output_format=miniaudio.SampleFormat.SIGNED16,
                nchannels=1,
                sample_rate=16000,
            )
            pcm = bytes(decoded.samples)
            if len(pcm) > 0:
                durum_verisi["tts_bilgi"] = f"OK ({len(pcm)} bayt)"
                return pcm
        except Exception as e:
            hatalar.append(f"miniaudio:{type(e).__name__}")

    if av is not None:
        try:
            pcm_buf = io.BytesIO()
            with av.open(io.BytesIO(mp3_veri), format="mp3") as container:
                resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
                for frame in container.decode(audio=0):
                    for resampled in resampler.resample(frame):
                        pcm_buf.write(resampled.to_ndarray().tobytes())
            pcm = pcm_buf.getvalue()
            if len(pcm) > 0:
                durum_verisi["tts_bilgi"] = f"OK-AV ({len(pcm)} bayt)"
                return pcm
        except Exception as e:
            hatalar.append(f"av:{type(e).__name__}")

    durum_verisi["tts_bilgi"] = "PCM Cozme Hatasi: " + ", ".join(hatalar)
    return b""

SENTIO_ROL = (
    "Sen Sentio adinda sevimli, zeki ve sicakkanli bir masaustu arkadas robotu ve ev koruyucususun. "
    "Kullaniciya samimi, kisa ve dogal Turkce yanit ver (en fazla 2 kisa cumle). "
    "Emoji kullanma cunku yanitin hoparlorden sesli okunacak."
)

AKTIF_MODELLER = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
]

def temiz_ayar():
    if types is None:
        return None
    try:
        return types.GenerateContentConfig(max_output_tokens=120)
    except Exception:
        return None

def aday_modelleri_getir(client) -> list[str]:
    liste = []
    if SECILI_MODEL:
        liste.append(SECILI_MODEL)
    for m in AKTIF_MODELLER:
        if m not in liste:
            liste.append(m)
    try:
        for m in client.models.list():
            ad = (getattr(m, "name", "") or "").replace("models/", "")
            if "flash" in ad and "image" not in ad and "audio" not in ad and "2.0" not in ad and ad not in liste:
                liste.append(ad)
    except Exception:
        pass
    return liste

def gemini_metin_yanit(soru: str) -> tuple[str, str]:
    global SECILI_MODEL
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "API anahtari ayarlanmamis.", "Render panelinde GEMINI_API_KEY eksik."
    if genai is None:
        return "Sunucu paketi eksik.", "Sunucuda google-genai paketi yuklu degil."
    client = genai.Client(api_key=api_key)
    son_hata = ""
    for model_adi in aday_modelleri_getir(client):
        try:
            yanit = client.models.generate_content(
                model=model_adi,
                contents=f"{SENTIO_ROL}\nKullanici mesaji: {soru}",
                config=temiz_ayar(),
            )
            if yanit and yanit.text:
                SECILI_MODEL = model_adi
                temiz = yanit.text.strip()
                return temiz, f"[{model_adi}] {temiz}"
        except Exception as e:
            son_hata = f"{model_adi}: {e}"
            continue
    return "Su an baglanti kuramadim, tekrar dener misin?", f"AI hatasi: {son_hata}"

def gemini_ses_yanit(wav_bayt: bytes) -> tuple[str, str]:
    global SECILI_MODEL
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "API anahtari eksik.", "Render ayarlarinda GEMINI_API_KEY eksik."
    if genai is None or types is None:
        return "Sunucu paketi eksik.", "Sunucuda google-genai paketi yuklu degil."

    temiz_wav = wav_standartlastir(wav_bayt)
    if not temiz_wav:
        return "Sesin cok kisa geldi, tekrar soyler misin?", f"Gecersiz WAV verisi ({len(wav_bayt)} bayt)"

    client = genai.Client(api_key=api_key)
    ses_parcasi = types.Part.from_bytes(data=temiz_wav, mime_type="audio/wav")
    son_hata = ""
    for model_adi in aday_modelleri_getir(client):
        try:
            yanit = client.models.generate_content(
                model=model_adi,
                contents=[
                    f"{SENTIO_ROL} Kullanicinin ses kaydini dinle ve dogrudan cevap ver.",
                    ses_parcasi,
                ],
                config=temiz_ayar(),
            )
            if yanit and yanit.text:
                SECILI_MODEL = model_adi
                temiz = yanit.text.strip()
                return temiz, f"[{model_adi}] {temiz}"
        except Exception as e:
            son_hata = f"{model_adi}: {e}"
            continue
    return "Sesini aldim ama su an yanit uretemedim.", f"Sesli AI hatasi ({len(temiz_wav)}B): {son_hata}"

@app.get("/")
def ana_sayfa():
    api_hazir = bool(os.environ.get("GEMINI_API_KEY", "").strip()) and (genai is not None)
    return {
        "durum": "aktif",
        "robot": "Sentio",
        "gemini_hazir": api_hazir,
        "secili_model": SECILI_MODEL,
        "tts_bilgi": durum_verisi["tts_bilgi"],
    }

@app.get("/durum")
def durum_getir():
    durum_verisi["saat"] = simdiki_saat()
    api_hazir = bool(os.environ.get("GEMINI_API_KEY", "").strip()) and (genai is not None)
    return {**durum_verisi, "gemini_hazir": api_hazir, "gecmis": olay_gecmisi}

@app.post("/zil-cal")
def zil_cal():
    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["tur"] = "ZIL"
    durum_verisi["ifade"] = "ZIL"
    durum_verisi["baslik"] = "MISAFIR BILDIRIMI (KAPI ZILI)"
    durum_verisi["metin"] = "Kapida biri var! Sentio sizi bilgilendiriyor."
    durum_verisi["ses_var"] = False
    durum_verisi["zil_aktif"] = True
    durum_verisi["acil_aktif"] = False
    kayit_ekle("ZIL", "Siyah butona basildi (Misafir / Kapi Zili)")
    return {"ok": True, "id": durum_verisi["id"]}

@app.post("/acil-durum")
def acil_durum():
    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["tur"] = "ACIL"
    durum_verisi["ifade"] = "ACIL"
    durum_verisi["baslik"] = "ACIL DURUM YARDIM CAGRISI!"
    durum_verisi["metin"] = "ACIL DURUM BUTONUNA BASILDI! Hemen kontrol edin!"
    durum_verisi["ses_var"] = False
    durum_verisi["zil_aktif"] = False
    durum_verisi["acil_aktif"] = True
    kayit_ekle("ACIL", "Kirmizi Acil Durum butonuna basildi!")
    return {"ok": True, "id": durum_verisi["id"]}

@app.post("/alarm-kapat")
def alarm_kapat():
    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["tur"] = "HAZIR"
    durum_verisi["ifade"] = "NORMAL"
    durum_verisi["baslik"] = "SENTIO UYANIK VE HAZIR"
    durum_verisi["metin"] = "Uyari kapatildi. Ev koruyucusu aktif."
    durum_verisi["ses_var"] = False
    durum_verisi["zil_aktif"] = False
    durum_verisi["acil_aktif"] = False
    kayit_ekle("BILGI", "Uyari / Alarm kapatildi")
    return {"ok": True}

@app.post("/ifade")
async def ifade_degistir(mod: str = Form(...), soz: str = Form("")):
    global son_pcm_verisi
    secilen = mod.strip().upper()
    pcm = await metni_pcm_yap(soz.strip()) if soz.strip() else b""
    son_pcm_verisi = pcm

    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["tur"] = "IFADE"
    durum_verisi["ifade"] = secilen
    durum_verisi["baslik"] = f"SENTIO MODU: {secilen}"
    durum_verisi["metin"] = tft_metin_temizle(soz.strip() or f"Mod degisti: {secilen}")[:90]
    durum_verisi["ses_var"] = len(pcm) > 0
    durum_verisi["zil_aktif"] = False
    durum_verisi["acil_aktif"] = False
    kayit_ekle("MOD", f"Sentio ifadesi: {secilen}" + (f" ({soz})" if soz else ""))
    return {"ok": True, "mod": secilen, "ses": len(pcm) > 0}

@app.get("/ses-pcm")
def ses_pcm_getir():
    return Response(
        content=son_pcm_verisi,
        media_type="application/octet-stream",
        headers={"Content-Length": str(len(son_pcm_verisi)), "Connection": "close"},
    )

@app.post("/sesli-sor")
async def sesli_sor(request: Request):
    global son_pcm_verisi
    wav_veri = await request.body()
    if not wav_veri or len(wav_veri) < 100:
        return Response(content=b"", media_type="application/octet-stream", headers={"Content-Length": "0"})

    sesli_cevap, log_detay = gemini_ses_yanit(wav_veri)
    pcm = await metni_pcm_yap(sesli_cevap)
    son_pcm_verisi = pcm

    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["tur"] = "SESLI"
    durum_verisi["baslik"] = "SENTIO SESLI SOHBET"
    durum_verisi["metin"] = tft_metin_temizle(sesli_cevap)[:90]
    durum_verisi["zil_aktif"] = False
    durum_verisi["acil_aktif"] = False
    kayit_ekle("SESLI", f"Sentio: {log_detay} [{durum_verisi['tts_bilgi']}]")
    return Response(
        content=pcm,
        media_type="application/octet-stream",
        headers={"Content-Length": str(len(pcm)), "Connection": "close"},
    )

@app.post("/anons")
async def anons_gonder(mesaj: str = Form(...)):
    global son_pcm_verisi
    temiz_mesaj = mesaj.strip()
    if not temiz_mesaj:
        return {"ok": False, "hata": "Bos mesaj"}

    pcm = await metni_pcm_yap(temiz_mesaj)
    son_pcm_verisi = pcm
    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["tur"] = "ANONS"
    durum_verisi["ifade"] = "MUTLU"
    durum_verisi["baslik"] = "SENTIO KONUSUYOR"
    durum_verisi["metin"] = tft_metin_temizle(temiz_mesaj)[:90]
    durum_verisi["ses_var"] = len(pcm) > 0
    durum_verisi["zil_aktif"] = False
    durum_verisi["acil_aktif"] = False
    kayit_ekle("SESLEN", f"{temiz_mesaj} [{durum_verisi['tts_bilgi']}]")
    return {"ok": True, "mesaj": temiz_mesaj, "ses": len(pcm) > 0, "bayt": len(pcm), "bilgi": durum_verisi["tts_bilgi"]}

@app.post("/metin-sor")
async def metin_sor(soru: str = Form(...)):
    global son_pcm_verisi
    temiz_soru = soru.strip()
    if not temiz_soru:
        return {"ok": False, "hata": "Bos soru"}

    sesli_cevap, log_detay = gemini_metin_yanit(temiz_soru)
    pcm = await metni_pcm_yap(sesli_cevap)
    son_pcm_verisi = pcm
    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["tur"] = "AI"
    durum_verisi["ifade"] = "MUTLU"
    durum_verisi["baslik"] = "SENTIO AI YANITI"
    durum_verisi["metin"] = tft_metin_temizle(sesli_cevap)[:90]
    durum_verisi["ses_var"] = len(pcm) > 0
    durum_verisi["zil_aktif"] = False
    durum_verisi["acil_aktif"] = False
    kayit_ekle("AI", f"{temiz_soru} -> {log_detay} [{durum_verisi['tts_bilgi']}]")
    return {"ok": True, "cevap": sesli_cevap, "ses": len(pcm) > 0, "bayt": len(pcm), "bilgi": durum_verisi["tts_bilgi"]}

HTML_PANEL = """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Sentio • Arkadaş Robot & Ev Koruyucusu</title>
  <style>
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
    body { margin: 0; background: #070b14; color: #f1f5f9; padding: 16px; display: flex; justify-content: center; }
    .wrap { width: 100%; max-width: 520px; }
    .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }
    .title { font-size: 20px; font-weight: 800; background: linear-gradient(90deg, #38bdf8, #34d399); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .badge { padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; background: #064e3b; color: #34d399; }
    .badge.zil { background: #78350f; color: #fde68a; animation: pulse 1s infinite; }
    .badge.acil { background: #7f1d1d; color: #fecaca; animation: pulse .5s infinite; }
    @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .4; } }
    .warn-bar { display: none; background: #451a03; border: 1px solid #f59e0b; color: #fde68a; padding: 10px 12px; border-radius: 12px; font-size: 12px; margin-bottom: 12px; }
    .card { background: #0f172a; border: 1px solid #1e293b; border-radius: 18px; padding: 16px; margin-bottom: 14px; box-shadow: 0 10px 28px rgba(0,0,0,.4); }
    .card.zil-box { border-color: #f59e0b; background: #1f1910; }
    .card.acil-box { border-color: #ef4444; background: #260e12; }
    .sec-title { font-size: 12px; text-transform: uppercase; letter-spacing: .08em; color: #94a3b8; margin: 0 0 12px 0; font-weight: 700; }
    .status-main { font-size: 17px; font-weight: 700; color: #fff; margin-bottom: 4px; }
    .status-sub { font-size: 14px; color: #cbd5e1; }
    .mood-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
    .btn-mood { background: #1e293b; color: #f8fafc; border: 1px solid #334155; padding: 10px 6px; border-radius: 14px; font-size: 12px; font-weight: 600; text-align: center; }
    .btn-mood span { display: block; font-size: 20px; margin-bottom: 4px; }
    .quick-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 12px; }
    button { border: none; border-radius: 12px; padding: 12px; font-size: 13px; font-weight: 600; cursor: pointer; transition: transform .08s, opacity .2s; }
    button:active { transform: scale(.97); }
    button:disabled { opacity: .55; cursor: not-allowed; }
    .btn-quick { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; text-align: left; }
    .btn-primary { width: 100%; background: linear-gradient(135deg, #0284c7, #2563eb); color: #fff; font-size: 14px; }
    .btn-ai { width: 100%; background: linear-gradient(135deg, #059669, #10b981); color: #fff; font-size: 14px; }
    .btn-stop { width: 100%; margin-top: 12px; background: #dc2626; color: #fff; display: none; }
    input[type=text] { width: 100%; padding: 13px; border-radius: 12px; border: 1px solid #334155; background: #070b14; color: #fff; font-size: 14px; margin-bottom: 10px; outline: none; }
    input[type=text]:focus { border-color: #38bdf8; }
    .toast { display: none; padding: 10px 12px; border-radius: 10px; font-size: 13px; margin-bottom: 12px; background: #0f2942; border: 1px solid #0284c7; color: #bae6fd; }
    .log-item { padding: 9px 0; border-bottom: 1px solid #1e293b; font-size: 13px; display: flex; gap: 8px; }
    .log-item:last-child { border-bottom: none; }
    .tag { font-weight: 700; color: #38bdf8; min-width: 68px; }
    .tag.ZIL { color: #fbbf24; }
    .tag.ACIL { color: #f87171; }
    .tag.AI, .tag.SESLI { color: #34d399; }
    .tag.MOD { color: #c084fc; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <div class="title">Sentio • Arkadaş Robot</div>
      <div id="connBadge" class="badge">CANLI • --:--</div>
    </div>

    <div id="apiWarn" class="warn-bar">
      ⚠️ <b>GEMINI_API_KEY Eksik:</b> Render panelindeki Environment sekmesinden API anahtarını eklediğinde yapay zeka sohbeti aktif olur.
    </div>

    <div id="toast" class="toast"></div>

    <div id="statusCard" class="card">
      <div class="sec-title">Sentio Canlı Durumu</div>
      <div id="stBaslik" class="status-main">Bağlanılıyor...</div>
      <div id="stMetin" class="status-sub">Lütfen bekleyin...</div>
      <button id="stopBtn" class="btn-stop" onclick="alarmKapat()">🔕 Uyarıyı / Alarmı Sustur</button>
    </div>

    <div class="card">
      <div class="sec-title">Sentio Yüz İfadesi & Ruh Hali</div>
      <div class="mood-grid">
        <button class="btn-mood" onclick="ifadeSec('MUTLU', 'Harika bir gün, yanındayım!')"><span>😊</span>Mutlu</button>
        <button class="btn-mood" onclick="ifadeSec('HAVALI', 'Ev koruyucusu görev başında!')"><span>😎</span>Koruyucu</button>
        <button class="btn-mood" onclick="ifadeSec('NORMAL', '')"><span>🤖</span>Uyanık</button>
        <button class="btn-mood" onclick="ifadeSec('UYKU', 'Biraz dinleniyorum, ihtiyacın olursa buradayım.')"><span>😴</span>Uyku</button>
      </div>
    </div>

    <div class="card">
      <div class="sec-title">Sentio Üzerinden Sesli Karşılama & Hatırlatıcı</div>
      <div class="quick-grid">
        <button class="btn-quick" onclick="anonsGonder('Hoş geldiniz! Sentio ev koruyucusu sizi selamlıyor.')">✨ Misafir Karşıla</button>
        <button class="btn-quick" onclick="anonsGonder('Küçük bir mola verip bir bardak su içme zamanı!')">💧 Su & Mola Hatırlat</button>
        <button class="btn-quick" onclick="anonsGonder('İlaç ve sağlık kontrolü saatiniz geldi, lütfen unutmayın.')">💊 İlaç Hatırlatıcı</button>
        <button class="btn-quick" onclick="anonsGonder('Her şey yolunda, güvenlik sistemi aktif durumda.')">🛡️ Güvenlik Raporu</button>
      </div>
      <form onsubmit="event.preventDefault(); anonsGonder(this.mesaj.value, this);">
        <input type="text" name="mesaj" placeholder="Sentio'nun kendi sesiyle söylemesini istediğin cümle..." required>
        <button type="submit" class="btn-primary">🔊 Sentio'ya Söylet</button>
      </form>
    </div>

    <div class="card">
      <div class="sec-title">Sentio AI Asistana Sor</div>
      <form onsubmit="event.preventDefault(); aiSor(this.soru.value, this);">
        <input type="text" name="soru" placeholder="Sentio'ya sohbet sorusu sor, şaka iste veya komut ver..." required>
        <button type="submit" class="btn-ai">🧠 AI Yanıtla ve Seslendir</button>
      </form>
    </div>

    <div class="card">
      <div class="sec-title">Etkileşim & Güvenlik Günlüğü</div>
      <div id="logList">Henüz kayıt yok.</div>
    </div>
  </div>

  <script>
    function bildirimGoster(metin) {
      const t = document.getElementById('toast');
      t.textContent = metin;
      t.style.display = 'block';
      setTimeout(() => { t.style.display = 'none'; }, 4000);
    }

    async function durumYenile() {
      try {
        const res = await fetch('/durum');
        const d = await res.json();
        document.getElementById('stBaslik').textContent = d.baslik;
        document.getElementById('stMetin').textContent = d.metin;
        document.getElementById('apiWarn').style.display = d.gemini_hazir ? 'none' : 'block';

        const badge = document.getElementById('connBadge');
        const card = document.getElementById('statusCard');
        const stopBtn = document.getElementById('stopBtn');
        badge.className = 'badge';
        card.className = 'card';
        stopBtn.style.display = 'none';

        if (d.acil_aktif) {
          badge.textContent = '🚨 ACİL DURUM • ' + d.saat;
          badge.classList.add('acil');
          card.classList.add('acil-box');
          stopBtn.style.display = 'block';
        } else if (d.zil_aktif) {
          badge.textContent = '🔔 MİSAFİR / ZİL • ' + d.saat;
          badge.classList.add('zil');
          card.classList.add('zil-box');
          stopBtn.style.display = 'block';
        } else {
          badge.textContent = 'CANLI • ' + d.saat;
        }

        const logList = document.getElementById('logList');
        if (d.gecmis && d.gecmis.length > 0) {
          logList.innerHTML = d.gecmis.map(item =>
            `<div class="log-item"><span class="tag ${item.tur}">[${item.saat}] ${item.tur}</span><span>${item.detay}</span></div>`
          ).join('');
        }
      } catch (e) {}
    }

    async function ifadeSec(mod, soz) {
      const fd = new FormData();
      fd.append('mod', mod);
      fd.append('soz', soz);
      const res = await fetch('/ifade', { method: 'POST', body: fd });
      const data = await res.json();
      if (data.ok) {
        bildirimGoster('🤖 Sentio modu güncellendi: ' + mod);
        durumYenile();
      }
    }

    async function alarmKapat() {
      await fetch('/alarm-kapat', { method: 'POST' });
      bildirimGoster('Uyarı kapatıldı.');
      durumYenile();
    }

    async function anonsGonder(mesaj, formEl) {
      if (!mesaj || !mesaj.trim()) return;
      const btn = formEl ? formEl.querySelector('button') : null;
      if (btn) { btn.disabled = true; btn.textContent = 'Sentio Hazırlanıyor...'; }
      try {
        const fd = new FormData();
        fd.append('mesaj', mesaj);
        const res = await fetch('/anons', { method: 'POST', body: fd });
        const data = await res.json();
        if (data.ok) {
          bildirimGoster((data.ses ? '🔊 Ses Hazır (' + data.bilgi + '): ' : '⚠️ ' + data.bilgi + ' -> ') + mesaj);
          if (formEl) formEl.reset();
          durumYenile();
        }
      } finally {
        if (btn) { btn.disabled = false; btn.textContent = "🔊 Sentio'ya Söylet"; }
      }
    }

    async function aiSor(soru, formEl) {
      if (!soru || !soru.trim()) return;
      const btn = formEl.querySelector('button');
      btn.disabled = true;
      btn.textContent = 'Sentio Düşünüyor...';
      try {
        const fd = new FormData();
        fd.append('soru', soru);
        const res = await fetch('/metin-sor', { method: 'POST', body: fd });
        const data = await res.json();
        if (data.ok) {
          bildirimGoster((data.ses ? '🔊 Ses Hazır (' + data.bilgi + '): ' : '⚠️ ' + data.bilgi + ' -> ') + data.cevap);
          formEl.reset();
          durumYenile();
        }
      } finally {
        btn.disabled = false;
        btn.textContent = '🧠 AI Yanıtla ve Seslendir';
      }
    }

    durumYenile();
    setInterval(durumYenile, 2000);
  </script>
</body>
</html>
"""

@app.get("/panel", response_class=HTMLResponse)
def panel_sayfasi():
    return HTML_PANEL
