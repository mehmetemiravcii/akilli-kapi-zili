import io
import os
from datetime import datetime, timedelta, timezone
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, Response
import edge_tts
import av

try:
    from gtts import gTTS
except Exception:
    gTTS = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None

app = FastAPI(title="Sentio - Akilli Ev Koruyucusu AI")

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
    "baslik": "SENTIO HAZIR",
    "metin": "BOOT basili tut: Konus",
    "ses_var": False,
    "zil_aktif": False,
    "acil_aktif": False,
}

son_pcm_verisi = b""
olay_gecmisi = []

def kayit_ekle(tur: str, detay: str):
    olay_gecmisi.insert(0, {"saat": simdiki_saat(), "tur": tur, "detay": detay})
    del olay_gecmisi[25:]

async def metni_pcm_yap(metin: str) -> bytes:
    mp3_buf = io.BytesIO()
    try:
        communicate = edge_tts.Communicate(metin, "tr-TR-AhmetNeural")
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_buf.write(chunk["data"])
    except Exception:
        mp3_buf = io.BytesIO()

    if mp3_buf.getbuffer().nbytes == 0 and gTTS is not None:
        try:
            mp3_buf = io.BytesIO()
            tts = gTTS(text=metin, lang="tr")
            tts.write_to_fp(mp3_buf)
        except Exception:
            return b""

    if mp3_buf.getbuffer().nbytes == 0:
        return b""

    mp3_buf.seek(0)
    try:
        pcm_buf = io.BytesIO()
        with av.open(mp3_buf, format="mp3") as container:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    pcm_buf.write(resampled.to_ndarray().tobytes())
        return pcm_buf.getvalue()
    except Exception:
        return b""

SENTIO_ROL = (
    "Sen Sentio adinda sevimli, zeki ve sicakkanli bir masaustu arkadas robotu ve ev koruyucususun. "
    "Kullaniciya samimi, kisa ve net Turkce yanit ver (en fazla 2 cumle). "
    "Emoji kullanma cunku yanitin sesli okunacak."
)

def gemini_metin_yanit(soru: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or genai is None:
        return f"Mesajiniz alindi: {soru}"
    client = genai.Client(api_key=api_key)
    for model_adi in ("gemini-2.5-flash", "gemini-2.0-flash"):
        try:
            yanit = client.models.generate_content(
                model=model_adi,
                contents=f"{SENTIO_ROL}\nKullanici mesaji: {soru}",
            )
            if yanit and yanit.text:
                return yanit.text.strip()
        except Exception:
            continue
    return f"Mesajiniz iletildi: {soru}"

def gemini_ses_yanit(wav_bayt: bytes) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or genai is None or types is None:
        return "Sesini duydum ama yapay zeka anahtari ayarlanmamis."
    client = genai.Client(api_key=api_key)
    ses_parcasi = types.Part.from_bytes(data=wav_bayt, mime_type="audio/wav")
    for model_adi in ("gemini-2.5-flash", "gemini-2.0-flash"):
        try:
            yanit = client.models.generate_content(
                model=model_adi,
                contents=[
                    f"{SENTIO_ROL} Kullanicinin ses kaydini dinle ve dogrudan cevap ver. Eger ses anlasilmiyorsa nazikce tekrar etmesini iste.",
                    ses_parcasi,
                ],
            )
            if yanit and yanit.text:
                return yanit.text.strip()
        except Exception:
            continue
    return "Sesini aldim ancak su an yanit olusturamadim, tekrar dener misin?"

@app.get("/")
def ana_sayfa():
    return {"durum": "aktif", "mesaj": "Sentio Ev Koruyucusu AI Hazir Kral!"}

@app.get("/durum")
def durum_getir():
    durum_verisi["saat"] = simdiki_saat()
    return {**durum_verisi, "gecmis": olay_gecmisi}

@app.post("/zil-cal")
def zil_cal():
    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["tur"] = "ZIL"
    durum_verisi["baslik"] = "KAPI ZILI CALINDI!"
    durum_verisi["metin"] = "Kapida biri var! Panelden yanit verebilirsiniz."
    durum_verisi["ses_var"] = False
    durum_verisi["zil_aktif"] = True
    durum_verisi["acil_aktif"] = False
    kayit_ekle("ZIL", "Kapida zile basildi (Siyah Buton)")
    return {"ok": True, "id": durum_verisi["id"]}

@app.post("/acil-durum")
def acil_durum():
    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["tur"] = "ACIL"
    durum_verisi["baslik"] = "ACIL DURUM CAGRISI!"
    durum_verisi["metin"] = "ACIL DURUM! Hemen kontrol edin!"
    durum_verisi["ses_var"] = False
    durum_verisi["zil_aktif"] = False
    durum_verisi["acil_aktif"] = True
    kayit_ekle("ACIL", "ACIL DURUM BUTONUNA BASILDI (Kirmizi Buton)")
    return {"ok": True, "id": durum_verisi["id"]}

@app.post("/alarm-kapat")
def alarm_kapat():
    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["tur"] = "HAZIR"
    durum_verisi["baslik"] = "SENTIO HAZIR"
    durum_verisi["metin"] = "Alarm susturuldu. Sistem beklemede."
    durum_verisi["ses_var"] = False
    durum_verisi["zil_aktif"] = False
    durum_verisi["acil_aktif"] = False
    kayit_ekle("BILGI", "Alarm ev sahibi tarafindan kapatildi")
    return {"ok": True}

@app.get("/ses-pcm")
def ses_pcm_getir():
    return Response(content=son_pcm_verisi, media_type="application/octet-stream")

@app.post("/sesli-sor")
async def sesli_sor(request: Request):
    wav_veri = await request.body()
    if not wav_veri or len(wav_veri) < 100:
        return Response(content=b"", media_type="application/octet-stream")

    cevap = gemini_ses_yanit(wav_veri)
    pcm = await metni_pcm_yap(cevap)

    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["tur"] = "SESLI"
    durum_verisi["baslik"] = "SENTIO SESLI SOHBET"
    durum_verisi["metin"] = tft_metin_temizle(cevap)[:90]
    durum_verisi["zil_aktif"] = False
    durum_verisi["acil_aktif"] = False
    kayit_ekle("SESLI", f"Sentio: {cevap}")
    return Response(content=pcm, media_type="application/octet-stream")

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
    durum_verisi["baslik"] = "EV SAHIBI MESAJI"
    durum_verisi["metin"] = tft_metin_temizle(temiz_mesaj)[:90]
    durum_verisi["ses_var"] = len(pcm) > 0
    durum_verisi["zil_aktif"] = False
    durum_verisi["acil_aktif"] = False
    kayit_ekle("ANONS", temiz_mesaj)
    return {"ok": True, "mesaj": temiz_mesaj, "ses": len(pcm) > 0}

@app.post("/metin-sor")
async def metin_sor(soru: str = Form(...)):
    global son_pcm_verisi
    temiz_soru = soru.strip()
    if not temiz_soru:
        return {"ok": False, "hata": "Bos soru"}

    cevap = gemini_metin_yanit(temiz_soru)
    pcm = await metni_pcm_yap(cevap)
    son_pcm_verisi = pcm
    durum_verisi["id"] += 1
    durum_verisi["saat"] = simdiki_saat()
    durum_verisi["tur"] = "AI"
    durum_verisi["baslik"] = "SENTIO AI YANITI"
    durum_verisi["metin"] = tft_metin_temizle(cevap)[:90]
    durum_verisi["ses_var"] = len(pcm) > 0
    durum_verisi["zil_aktif"] = False
    durum_verisi["acil_aktif"] = False
    kayit_ekle("AI", f"{temiz_soru} -> {cevap}")
    return {"ok": True, "cevap": cevap, "ses": len(pcm) > 0}

HTML_PANEL = """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Sentio • Ev Koruyucusu AI</title>
  <style>
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
    body { margin: 0; background: #090d16; color: #f1f5f9; padding: 16px; display: flex; justify-content: center; }
    .wrap { width: 100%; max-width: 520px; }
    .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }
    .title { font-size: 20px; font-weight: 700; color: #38bdf8; }
    .badge { padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; background: #064e3b; color: #34d399; }
    .badge.zil { background: #78350f; color: #fde68a; animation: pulse 1s infinite; }
    .badge.acil { background: #7f1d1d; color: #fecaca; animation: pulse .5s infinite; }
    @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .4; } }
    .card { background: #111827; border: 1px solid #1f2937; border-radius: 16px; padding: 16px; margin-bottom: 14px; box-shadow: 0 8px 24px rgba(0,0,0,.35); }
    .card.zil-box { border-color: #f59e0b; background: #1f1910; }
    .card.acil-box { border-color: #ef4444; background: #260e12; }
    .sec-title { font-size: 13px; text-transform: uppercase; letter-spacing: .06em; color: #94a3b8; margin: 0 0 12px 0; font-weight: 700; }
    .status-main { font-size: 18px; font-weight: 700; color: #fff; margin-bottom: 4px; }
    .status-sub { font-size: 14px; color: #cbd5e1; }
    .quick-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 12px; }
    button { border: none; border-radius: 12px; padding: 12px; font-size: 14px; font-weight: 600; cursor: pointer; transition: transform .08s, opacity .2s; }
    button:active { transform: scale(.98); }
    button:disabled { opacity: .55; cursor: not-allowed; }
    .btn-quick { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; text-align: left; }
    .btn-primary { width: 100%; background: linear-gradient(135deg, #0284c7, #2563eb); color: #fff; }
    .btn-ai { width: 100%; background: linear-gradient(135deg, #059669, #10b981); color: #fff; }
    .btn-stop { width: 100%; margin-top: 12px; background: #dc2626; color: #fff; display: none; }
    input[type=text] { width: 100%; padding: 13px; border-radius: 12px; border: 1px solid #334155; background: #090d16; color: #fff; font-size: 15px; margin-bottom: 10px; outline: none; }
    input[type=text]:focus { border-color: #38bdf8; }
    .toast { display: none; padding: 10px 12px; border-radius: 10px; font-size: 13px; margin-bottom: 12px; background: #0f2942; border: 1px solid #0284c7; color: #bae6fd; }
    .log-item { padding: 9px 0; border-bottom: 1px solid #1f2937; font-size: 13px; display: flex; gap: 8px; }
    .log-item:last-child { border-bottom: none; }
    .tag { font-weight: 700; color: #38bdf8; min-width: 58px; }
    .tag.ZIL { color: #fbbf24; }
    .tag.ACIL { color: #f87171; }
    .tag.AI, .tag.SESLI { color: #34d399; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <div class="title">Sentio • Ev Koruyucusu</div>
      <div id="connBadge" class="badge">CANLI • --:--</div>
    </div>

    <div id="toast" class="toast"></div>

    <div id="statusCard" class="card">
      <div class="sec-title">Robot Durumu</div>
      <div id="stBaslik" class="status-main">Yükleniyor...</div>
      <div id="stMetin" class="status-sub">Sunucuya bağlanılıyor...</div>
      <button id="stopBtn" class="btn-stop" onclick="alarmKapat()">🔕 Alarmı / Uyarıyı Kapat</button>
    </div>

    <div class="card">
      <div class="sec-title">Sentio Üzerinden Sesli Konuş</div>
      <div class="quick-grid">
        <button class="btn-quick" onclick="anonsGonder('Hoş geldiniz, hemen kapıyı açıyorum.')">🚪 Hemen açıyorum</button>
        <button class="btn-quick" onclick="anonsGonder('Kargoyu kapının önüne bırakabilirsiniz, teşekkürler.')">📦 Kapıya bırakın</button>
        <button class="btn-quick" onclick="anonsGonder('Şu an müsait değilim, daha sonra geliniz.')">⏳ Müsait değilim</button>
        <button class="btn-quick" onclick="anonsGonder('Bir dakika bekleyin, geliyorum.')">👋 1 dk bekleyin</button>
      </div>
      <form onsubmit="event.preventDefault(); anonsGonder(this.mesaj.value, this);">
        <input type="text" name="mesaj" placeholder="Sentio hoparlöründen okunacak mesaj..." required>
        <button type="submit" class="btn-primary">🔊 Sentio'ya Söylet</button>
      </form>
    </div>

    <div class="card">
      <div class="sec-title">Sentio AI Asistana Yaz</div>
      <form onsubmit="event.preventDefault(); aiSor(this.soru.value, this);">
        <input type="text" name="soru" placeholder="Sentio'ya bir soru sorun veya komut verin..." required>
        <button type="submit" class="btn-ai">✨ AI Yanıtla ve Seslendir</button>
      </form>
    </div>

    <div class="card">
      <div class="sec-title">Canlı Etkileşim Geçmişi</div>
      <div id="logList">Henüz kayıt yok.</div>
    </div>
  </div>

  <script>
    function bildirimGoster(metin) {
      const t = document.getElementById('toast');
      t.textContent = metin;
      t.style.display = 'block';
      setTimeout(() => { t.style.display = 'none'; }, 3500);
    }

    async function durumYenile() {
      try {
        const res = await fetch('/durum');
        const d = await res.json();
        document.getElementById('stBaslik').textContent = d.baslik;
        document.getElementById('stMetin').textContent = d.metin;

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
          badge.textContent = '🔔 ZİL ÇALIYOR • ' + d.saat;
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

    async function alarmKapat() {
      await fetch('/alarm-kapat', { method: 'POST' });
      bildirimGoster('Uyari kapatildi.');
      durumYenile();
    }

    async function anonsGonder(mesaj, formEl) {
      if (!mesaj || !mesaj.trim()) return;
      const btn = formEl ? formEl.querySelector('button') : null;
      if (btn) { btn.disabled = true; btn.textContent = 'Gönderiliyor...'; }
      try {
        const fd = new FormData();
        fd.append('mesaj', mesaj);
        const res = await fetch('/anons', { method: 'POST', body: fd });
        const data = await res.json();
        if (data.ok) {
          bildirimGoster((data.ses ? '🔊 Sesle iletildi: ' : '📺 Ekrana iletildi: ') + mesaj);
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
          bildirimGoster((data.ses ? '🔊 Sentio Yanıtladı: ' : '📺 Sentio Yazdı: ') + data.cevap);
          formEl.reset();
          durumYenile();
        }
      } finally {
        btn.disabled = false;
        btn.textContent = '✨ AI Yanıtla ve Seslendir';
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
