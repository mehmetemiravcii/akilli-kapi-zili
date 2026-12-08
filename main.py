import os
import io
import wave
import struct
import asyncio
import subprocess
from datetime import datetime, timezone, timedelta
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
import edge_tts
from google import genai
from google.genai import types

app = FastAPI(title="Sentio AI - Akilli Kapi Zili")

# Render Environment Variables uzerinden GEMINI_API_KEY okunur
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else genai.Client()

MODEL_LISTESI = [
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]

durum = {
    "id": 1,
    "tur": "HAZIR",
    "ifade": "NORMAL",
    "metin": "BOOT basili tut: Konus",
    "ses_var": False,
}

son_pcm_veri = b""
loglar = []


def tr_saat() -> str:
    tz = timezone(timedelta(hours=3))
    return datetime.now(tz).strftime("%H:%M")


def log_ekle(tur: str, mesaj: str):
    kayit = f"[{tr_saat()}] {tur} {mesaj}"
    loglar.insert(0, kayit)
    if len(loglar) > 30:
        loglar.pop()
    print(kayit, flush=True)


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


async def metni_pcm_yap(metin: str) -> bytes:
    if not metin.strip():
        return b""

    communicate = edge_tts.Communicate(metin, "tr-TR-AhmetNeural", rate="+4%")
    mp3_tampon = io.BytesIO()
    async for parca in communicate.stream():
        if parca["type"] == "audio":
            mp3_tampon.write(parca["data"])

    mp3_bayt = mp3_tampon.getvalue()
    if not mp3_bayt:
        return b""

    # Oncelikle PyAV (av) ile 16kHz 16-bit mono PCM donusumu dene
    try:
        import av

        giris = av.open(io.BytesIO(mp3_bayt), format="mp3")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        pcm_parcalar = []
        for kare in giris.decode(audio=0):
            for yeni_kare in resampler.resample(kare):
                pcm_parcalar.append(bytes(yeni_kare.planes[0]))
        for yeni_kare in resampler.resample(None):
            pcm_parcalar.append(bytes(yeni_kare.planes[0]))
        return b"".join(pcm_parcalar)
    except Exception:
        pass

    # Yedek olarak ffmpeg ile 16kHz 16-bit mono PCM donusumu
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


def gemini_ses_yanit(wav_veri: bytes) -> tuple[str, str]:
    sistem_komutu = (
        "Sen Sentio adinda samimi, zeki ve dogal konusan bir akilli kapi zili ve ev asistanisin. "
        "Kullanicinin sesli sorusuna 1 veya 2 tam, akici Turkce cumleyle cevap ver. "
        "Cumleyi asla yarim birakma; yildiz, markdown veya emoji kullanma."
    )

    son_hata = ""
    for model_adi in MODEL_LISTESI:
        try:
            ayar_param = {
                "system_instruction": sistem_komutu,
                "max_output_tokens": 350,
                "temperature": 0.7,
            }
            if "2.5" in model_adi or "3." in model_adi:
                ayar_param["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

            yanit = client.models.generate_content(
                model=model_adi,
                contents=[
                    types.Part.from_bytes(data=wav_veri, mime_type="audio/wav"),
                    "Kullanicinin sesini dinle ve dogal Turkce ile tam cumle kurarak cevap ver.",
                ],
                config=types.GenerateContentConfig(**ayar_param),
            )
            metin = (yanit.text or "").strip().replace("*", "").replace("#", "")
            if metin:
                return model_adi, metin
        except Exception as e:
            son_hata = str(e)
            continue

    log_ekle("HATA", f"Gemini yanit veremedi: {son_hata[:120]}")
    return "yedek", "Su an baglantida kisa bir gecikme var, tekrar sorabilir misin?"


@app.get("/", response_class=HTMLResponse)
async def ana_sayfa():
    return """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sentio AI Kontrol Paneli</title>
<style>
  body { background:#0b0f19; color:#e2e8f0; font-family:system-ui,sans-serif; margin:0; padding:16px; }
  .kutu { max-width:540px; margin:auto; background:#111827; border:1px solid #1f2937; border-radius:14px; padding:18px; }
  h2 { margin:0 0 14px; color:#38bdf8; font-size:20px; }
  .satir { display:flex; gap:10px; margin-bottom:12px; }
  button { flex:1; padding:12px; border:none; border-radius:10px; font-weight:600; cursor:pointer; font-size:14px; }
  .zil { background:#f59e0b; color:#000; }
  .acil { background:#ef4444; color:#fff; }
  .gonder { background:#10b981; color:#000; }
  input, select { width:100%; box-sizing:border-box; padding:11px; border-radius:10px; border:1px solid #374151; background:#1f2937; color:#fff; margin-bottom:10px; }
  .loglar { background:#060911; border:1px solid #1f2937; border-radius:10px; padding:12px; height:260px; overflow-y:auto; font-family:monospace; font-size:12px; color:#34d399; }
  .log-satir { margin-bottom:6px; border-bottom:1px solid #111827; padding-bottom:4px; }
</style>
</head>
<body>
<div class="kutu">
  <h2>Sentio AI - Akilli Kapi Zili</h2>
  <div class="satir">
    <button class="zil" onclick="komut('/zil', {})">Kapi Zili Cal</button>
    <button class="acil" onclick="komut('/acil', {})">Acil Durum Alarmi</button>
  </div>
  <input id="mesaj" placeholder="Sentio'nun soyleyecegi mesaji yaz..." />
  <select id="ifade">
    <option value="NORMAL">Ifade: Normal</option>
    <option value="MUTLU">Ifade: Mutlu</option>
    <option value="UYKU">Ifade: Uyku</option>
  </select>
  <div class="satir">
    <button class="gonder" onclick="mesajGonder()">Sentio Sesli Konussun</button>
  </div>
  <div class="loglar" id="logKutu">Yukleniyor...</div>
</div>
<script>
async function komut(url, veri) {
  await fetch(url, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(veri) });
  logYenile();
}
function mesajGonder() {
  const m = document.getElementById('mesaj').value;
  const f = document.getElementById('ifade').value;
  komut('/mesaj', { metin: m, ifade: f, sesli: true });
  document.getElementById('mesaj').value = '';
}
async function logYenile() {
  const r = await fetch('/loglar');
  const d = await r.json();
  document.getElementById('logKutu').innerHTML = d.loglar.map(x => `<div class="log-satir">${x}</div>`).join('');
}
setInterval(logYenile, 2000);
logYenile();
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

    log_ekle("SESLI", f"Sentio: [{model_adi}] {cevap_metni} [OK ({len(pcm_veri)} bayt)]")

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
