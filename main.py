import os
import re
import io
import wave
import time
import asyncio
import subprocess
from datetime import datetime, timezone, timedelta
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
import edge_tts
from google import genai
from google.genai import types

app = FastAPI(title="Sentio AI - Akilli Kapi Zili")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else genai.Client()

durum = {
    "id": 1,
    "tur": "HAZIR",
    "ifade": "NORMAL",
    "metin": "BOOT basili tut: Konus",
    "ses_var": False,
}

son_pcm_veri = b""
loglar = []
sohbet_gecmisi = []
aktif_modeller_cache = []
cache_zamani = 0.0


def tr_simdi() -> datetime:
    tz = timezone(timedelta(hours=3))
    return datetime.now(tz)


def tr_saat() -> str:
    return tr_simdi().strftime("%H:%M")


def log_ekle(tur: str, mesaj: str):
    kayit = {"saat": tr_saat(), "tur": tur, "mesaj": mesaj}
    loglar.insert(0, kayit)
    if len(loglar) > 35:
        loglar.pop()
    print(f"[{kayit['saat']}] {tur}: {mesaj}", flush=True)


def wav_standartlastir(ham_veri: bytes) -> bytes:
    if len(ham_veri) > 44 and ham_veri[:4] == b"RIFF":
        return ham_veri
    tampon = io.BytesIO()
    with wave.open(tampon, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(ham_veri)
    return tampon.getvalue()


def metin_temizle(metin: str) -> str:
    temiz = re.sub(r"\b0\d{3}\b", "", metin)
    temiz = re.sub(r"[^\w\s.,!?çğıöşüÇĞİÖŞÜ'\"-]", "", temiz)
    return re.sub(r"\s+", " ", temiz).strip()


def kullanilabilir_modelleri_al() -> list[str]:
    global aktif_modeller_cache, cache_zamani
    simdi = time.monotonic()
    if aktif_modeller_cache and (simdi - cache_zamani < 1800):
        return aktif_modeller_cache

    bulunan = []
    try:
        for m in client.models.list():
            ad = (getattr(m, "name", "") or "").replace("models/", "")
            if not ad:
                continue
            if any(k in ad.lower() for k in ["embedding", "imagen", "veo", "aqa", "tts"]):
                continue
            if "gemini" in ad.lower():
                bulunan.append(ad)
    except Exception as e:
        log_ekle("HATA", f"Model listesi alinamadi: {str(e)[:100]}")

    # Oncelik sirasi: flash-lite / flash varyantlari once
    oncelik = [
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash-lite",
        "gemini-3.5-flash",
        "gemini-2.5-flash",
        "gemini-1.5-flash",
    ]
    sirali = []
    for p in oncelik:
        for b in bulunan:
            if p in b and b not in sirali:
                sirali.append(b)
    for b in bulunan:
        if b not in sirali:
            sirali.append(b)

    if not sirali:
        sirali = ["gemini-3.5-flash", "gemini-2.5-flash-lite"]

    aktif_modeller_cache = sirali[:6]
    cache_zamani = simdi
    log_ekle("PANEL", f"Aktif modeller: {', '.join(aktif_modeller_cache[:3])}")
    return aktif_modeller_cache


def model_cagir_guvenli(contents, config: types.GenerateContentConfig) -> tuple[str, str]:
    modeller = kullanilabilir_modelleri_al()
    for model_adi in modeller:
        for deneme in range(2):
            try:
                yanit = client.models.generate_content(
                    model=model_adi,
                    contents=contents,
                    config=config,
                )
                metin = metin_temizle(yanit.text or "")
                if metin:
                    return model_adi, metin
                break
            except Exception as e:
                hata_str = str(e)
                if "429" in hata_str or "RESOURCE_EXHAUSTED" in hata_str:
                    if deneme == 0:
                        time.sleep(1.5)
                        continue
                    log_ekle("HATA", f"Kota ({model_adi}): limit doldu, diger modele geciliyor")
                    break
                if "404" in hata_str or "NOT_FOUND" in hata_str:
                    log_ekle("HATA", f"Model kapali ({model_adi}), listeden cikariliyor")
                    if model_adi in aktif_modeller_cache:
                        aktif_modeller_cache.remove(model_adi)
                    break
                log_ekle("HATA", f"API ({model_adi}): {hata_str[:120]}")
                break
    return "", ""


async def metni_pcm_yap(metin: str) -> bytes:
    temiz_metin = metin_temizle(metin)
    if not temiz_metin:
        return b""

    communicate = edge_tts.Communicate(temiz_metin, "tr-TR-AhmetNeural", rate="+3%")
    mp3_tampon = io.BytesIO()
    async for parca in communicate.stream():
        if parca["type"] == "audio":
            mp3_tampon.write(parca["data"])

    mp3_bayt = mp3_tampon.getvalue()
    if not mp3_bayt:
        return b""

    try:
        import av

        giris = av.open(io.BytesIO(mp3_bayt), format="mp3")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        pcm_parcalar = []
        for kare in giris.decode(audio=0):
            for yeni_kare in resampler.resample(kare):
                pcm_parcalar.append(yeni_kare.to_ndarray().tobytes())
        for yeni_kare in resampler.resample(None):
            pcm_parcalar.append(yeni_kare.to_ndarray().tobytes())
        return b"".join(pcm_parcalar)
    except Exception:
        pass

    proc = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "quiet",
            "-i",
            "pipe:0",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "pipe:1",
        ],
        input=mp3_bayt,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return proc.stdout


def sesi_metne_cevir(wav_veri: bytes) -> str:
    _, metin = model_cagir_guvenli(
        contents=[
            types.Part.from_bytes(data=wav_veri, mime_type="audio/wav"),
            "Bu ses kaydinda kullanicinin soyledigi Turkce cumleyi hic yorum eklemeden, sadece duz metin olarak yaz.",
        ],
        config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=300),
    )
    return metin


def gemini_ses_yanit(wav_veri: bytes) -> tuple[str, str]:
    soru_metni = sesi_metne_cevir(wav_veri)
    if not soru_metni:
        return "hata", "Sesini tam anlayamadim, tusa basili tutarak tekrar soyler misin?"

    log_ekle("SORU", soru_metni)

    simdi = tr_simdi().strftime("%d.%m.%Y %H:%M")
    gecmis_metin = ""
    if sohbet_gecmisi:
        gecmis_metin = " Onceki konusma ozeti: " + " | ".join(sohbet_gecmisi[-4:])

    sistem_komutu = (
        f"Sen Sentio adinda samimi, zeki ve dogal konusan bir akilli kapi zili ve ev asistanisin. "
        f"Su anki gercek tarih ve saat: {simdi} (Turkiye saati). "
        f"Hava durumu, sicaklik, haber veya guncel bilgi sorulursa mutlaka Google Search aracini kullan ve gercek veriyi soyle. "
        f"Kullanicinin sorusuna 1 veya 2 tam, akici Turkce cumleyle cevap ver. "
        f"Cumleyi asla yarim birakma; yildiz, markdown veya emoji kullanma." + gecmis_metin
    )

    # Once Google Search ile dene; desteklemeyen model olursa aramasiz dene
    model_adi, cevap = model_cagir_guvenli(
        contents=soru_metni,
        config=types.GenerateContentConfig(
            system_instruction=sistem_komutu,
            max_output_tokens=900,
            temperature=0.6,
            tools=[{"google_search": {}}],
        ),
    )
    if not cevap:
        model_adi, cevap = model_cagir_guvenli(
            contents=soru_metni,
            config=types.GenerateContentConfig(
                system_instruction=sistem_komutu,
                max_output_tokens=900,
                temperature=0.6,
            ),
        )

    if cevap:
        sohbet_gecmisi.append(f"Kullanici: {soru_metni} -> Sentio: {cevap}")
        if len(sohbet_gecmisi) > 6:
            sohbet_gecmisi.pop(0)
        return model_adi, cevap

    return "yedek", "API kotasi su an dolu, birkac saniye sonra tekrar dener misin?"


@app.get("/", response_class=HTMLResponse)
@app.get("/panel", response_class=HTMLResponse)
async def ana_sayfa():
    return """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sentio AI | Akilli Ev ve Kapi Kontrolu</title>
<style>
  :root {
    --bg: #070b14;
    --card: #0f172a;
    --card-border: #1e293b;
    --accent: #38bdf8;
    --text: #f1f5f9;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 18px 14px 40px;
    background: radial-gradient(circle at top, #0f1d36 0%, var(--bg) 55%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  .wrap { max-width: 600px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
  .header {
    background: rgba(15, 23, 42, 0.88);
    border: 1px solid var(--card-border);
    border-radius: 18px;
    padding: 16px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .avatar {
    width: 44px; height: 44px; border-radius: 13px;
    background: linear-gradient(135deg, #0284c7, #22d3ee);
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 18px; color: #04101d;
  }
  .brand h1 { margin: 0; font-size: 18px; }
  .brand span { font-size: 12px; color: var(--muted); }
  .status-box { text-align: right; }
  .badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 10px; border-radius: 999px; font-size: 11px; font-weight: 700;
    background: rgba(16, 185, 129, 0.14); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3);
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: #10b981; }
  .clock { margin-top: 5px; font-size: 12px; color: var(--muted); }
  .card {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid var(--card-border);
    border-radius: 18px;
    padding: 16px;
  }
  .card-title {
    font-size: 12px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.8px; color: var(--muted); margin: 0 0 12px;
  }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .btn {
    border: none; border-radius: 13px; padding: 13px 10px;
    font-weight: 700; font-size: 13px; cursor: pointer;
    display: flex; flex-direction: column; align-items: center; gap: 5px;
  }
  .btn-zil { background: linear-gradient(135deg, #f59e0b, #d97706); color: #090d16; }
  .btn-misafir { background: linear-gradient(135deg, #38bdf8, #0284c7); color: #04101d; }
  .btn-acil { background: linear-gradient(135deg, #ef4444, #b91c1c); color: #fff; }
  .moods { display: flex; gap: 8px; margin-bottom: 10px; }
  .mood-btn {
    flex: 1; padding: 9px; border-radius: 11px; border: 1px solid #334155;
    background: #1e293b; color: var(--muted); font-weight: 600; font-size: 12px; cursor: pointer;
  }
  .mood-btn.active {
    background: rgba(56, 189, 248, 0.16); border-color: var(--accent); color: var(--accent);
  }
  .input-row { display: flex; gap: 8px; }
  input {
    flex: 1; background: #090f1d; border: 1px solid #334155; color: #fff;
    border-radius: 12px; padding: 12px 14px; font-size: 14px; outline: none;
  }
  .btn-send {
    background: linear-gradient(135deg, #10b981, #059669); color: #04150e;
    border: none; border-radius: 12px; padding: 0 18px; font-weight: 700; font-size: 13px; cursor: pointer;
  }
  .log-box {
    background: #050810; border: 1px solid #1e293b; border-radius: 12px;
    padding: 12px; height: 280px; overflow-y: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
  }
  .log-item { padding: 7px 0; border-bottom: 1px solid #0f172a; line-height: 1.45; }
  .log-time { color: #64748b; }
  .tag { padding: 2px 6px; border-radius: 5px; font-size: 10px; font-weight: 700; margin: 0 5px; }
  .tag-SORU { background: rgba(168, 85, 247, 0.18); color: #c084fc; }
  .tag-SESLI { background: rgba(56, 189, 248, 0.16); color: #38bdf8; }
  .tag-PANEL { background: rgba(16, 185, 129, 0.16); color: #34d399; }
  .tag-ZIL { background: rgba(245, 158, 11, 0.2); color: #fbbf24; }
  .tag-ACIL { background: rgba(239, 68, 68, 0.22); color: #f87171; }
  .tag-HATA { background: rgba(239, 68, 68, 0.22); color: #f87171; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div class="brand">
      <div class="avatar">S</div>
      <div>
        <h1>SENTIO AI</h1>
        <span>Akıllı Kapı Zili & Ev Asistanı</span>
      </div>
    </div>
    <div class="status-box">
      <div class="badge"><span class="dot"></span><span id="durumYazi">HAZIR</span></div>
      <div class="clock" id="saatYazi">--:--</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Kapı & Güvenlik Kontrolleri</div>
    <div class="grid-3">
      <button class="btn btn-zil" onclick="komut('/zil', {})"><span>🔔</span><span>Kapı Zili</span></button>
      <button class="btn btn-misafir" onclick="hizliAnons('Hoş geldiniz! Sentio ev koruyucusu sizi selamlıyor.', 'MUTLU')"><span>👋</span><span>Misafir Karşıla</span></button>
      <button class="btn btn-acil" onclick="komut('/acil', {})"><span>🚨</span><span>Acil Alarm</span></button>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Sentio Sesli Anons & Robot İfadesi</div>
    <div class="moods">
      <button class="mood-btn active" id="m-NORMAL" onclick="ifadeSec('NORMAL')">😐 Normal</button>
      <button class="mood-btn" id="m-MUTLU" onclick="ifadeSec('MUTLU')">😄 Mutlu</button>
      <button class="mood-btn" id="m-UYKU" onclick="ifadeSec('UYKU')">😴 Uyku</button>
    </div>
    <div class="input-row">
      <input id="mesaj" placeholder="Sentio'nun sesli söyleyeceği mesajı yaz..." onkeydown="if(event.key==='Enter') mesajGonder()" />
      <button class="btn-send" onclick="mesajGonder()">Konuştur</button>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Canlı Sistem & AI Akışı</div>
    <div class="log-box" id="logKutu">Bağlanıyor...</div>
  </div>
</div>

<script>
let seciliIfade = 'NORMAL';

function ifadeSec(yeni) {
  seciliIfade = yeni;
  document.querySelectorAll('.mood-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('m-' + yeni).classList.add('active');
}

async function komut(url, veri) {
  await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(veri)
  });
  verileriYenile();
}

function hizliAnons(metin, ifade) {
  ifadeSec(ifade);
  komut('/mesaj', { metin: metin, ifade: ifade, sesli: true });
}

function mesajGonder() {
  const inp = document.getElementById('mesaj');
  const metin = inp.value.trim();
  if (!metin) return;
  komut('/mesaj', { metin: metin, ifade: seciliIfade, sesli: true });
  inp.value = '';
}

async function verileriYenile() {
  try {
    const [rDurum, rLog] = await Promise.all([fetch('/durum'), fetch('/loglar')]);
    const d = await rDurum.json();
    const l = await rLog.json();

    document.getElementById('saatYazi').textContent = d.saat;
    document.getElementById('durumYazi').textContent = d.tur === 'HAZIR' ? d.ifade : d.tur;

    document.getElementById('logKutu').innerHTML = l.loglar.map(x =>
      `<div class="log-item"><span class="log-time">[${x.saat}]</span><span class="tag tag-${x.tur}">${x.tur}</span><span>${x.mesaj}</span></div>`
    ).join('');
  } catch (e) {}
}

setInterval(verileriYenile, 2000);
verileriYenile();
</script>
</body>
</html>"""


@app.get("/durum")
async def durum_getir():
    return {
        "id": durum["id"],
        "saat": tr_saat(),
        "tur": durum["tur"],
        "ifade": durum["ifade"],
        "metin": durum["metin"],
        "ses_var": durum["ses_var"],
    }


@app.get("/loglar")
async def loglari_getir():
    return {"loglar": loglar}


@app.get("/ses-pcm")
async def ses_pcm_getir():
    durum["ses_var"] = False
    return Response(
        content=son_pcm_veri,
        media_type="application/octet-stream",
        headers={"Content-Length": str(len(son_pcm_veri)), "Connection": "close"},
    )


@app.post("/sesli-sor")
async def sesli_sor(request: Request):
    global son_pcm_veri
    ham_ses = await request.body()
    wav_veri = wav_standartlastir(ham_ses)

    model_adi, cevap_metni = await asyncio.to_thread(gemini_ses_yanit, wav_veri)
    pcm_veri = await metni_pcm_yap(cevap_metni)
    son_pcm_veri = pcm_veri

    durum["tur"] = "HAZIR"
    durum["ifade"] = "NORMAL"
    durum["metin"] = cevap_metni[:60]
    durum["ses_var"] = False

    log_ekle("SESLI", f"[{model_adi}] {cevap_metni}")

    return Response(
        content=pcm_veri,
        media_type="application/octet-stream",
        headers={"Content-Length": str(len(pcm_veri)), "Connection": "close"},
    )


@app.post("/zil")
async def zil_cal():
    durum["id"] += 1
    durum["tur"] = "ZIL"
    durum["metin"] = "Kapida misafir var!"
    durum["ses_var"] = False
    log_ekle("ZIL", "Kapi zili tetiklendi")
    return JSONResponse({"ok": True})


@app.post("/acil")
async def acil_cal():
    durum["id"] += 1
    durum["tur"] = "ACIL"
    durum["metin"] = "ACIL DURUM YARDIM CAGRISI!"
    durum["ses_var"] = False
    log_ekle("ACIL", "Acil durum alarmi tetiklendi")
    return JSONResponse({"ok": True})


@app.post("/mesaj")
async def panel_mesaj(request: Request):
    global son_pcm_veri
    veri = await request.json()
    metin = str(veri.get("metin", "")).strip()
    ifade = str(veri.get("ifade", "NORMAL")).upper()
    sesli = bool(veri.get("sesli", True))

    if metin and sesli:
        son_pcm_veri = await metni_pcm_yap(metin)
        durum["ses_var"] = len(son_pcm_veri) > 0
    else:
        durum["ses_var"] = False

    durum["id"] += 1
    durum["tur"] = "HAZIR"
    durum["ifade"] = ifade
    durum["metin"] = metin if metin else "BOOT basili tut: Konus"
    log_ekle("PANEL", f"[{ifade}] {metin}")
    return JSONResponse({"ok": True})
