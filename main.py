import asyncio
import base64
import io
import json
import os
import subprocess
import tempfile
import unicodedata
import urllib.error
import urllib.request
import wave
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

app = FastAPI(title="Sentio Akilli Kapi Zili")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()

TR_TZ = timezone(timedelta(hours=3))


def tr_saat() -> str:
    return datetime.now(TR_TZ).strftime("%H:%M")


def tr_tam_zaman() -> str:
    return datetime.now(TR_TZ).strftime("%d.%m %H:%M:%S")


def ascii_temizle(metin: str) -> str:
    donusum = str.maketrans("çÇğĞıİöÖşŞüÜ", "cCgGiIoOsSuU")
    temiz = metin.translate(donusum)
    temiz = unicodedata.normalize("NFKD", temiz).encode("ascii", "ignore").decode("ascii")
    return " ".join(temiz.split())[:180]


durum_state = {
    "id": 1,
    "tur": "HAZIR",
    "ifade": "NORMAL",
    "metin": "Dinlemek icin tusa basili tutun",
    "ses_var": False,
    "bekleyen_pcm": b"",
    "son_olay_zamani": "",
    "hareketler": [],
}

kamera_state = {
    "jpeg": b"",
    "saat": "",
    "istek": False,
}


def hareket_ekle(aciklama: str):
    kayit = f"[{tr_tam_zaman()}] {aciklama}"
    durum_state["hareketler"].insert(0, kayit)
    del durum_state["hareketler"][5:]


def durum_guncelle(
    tur: str | None = None,
    ifade: str | None = None,
    metin: str | None = None,
    ses_pcm: bytes | None = None,
):
    durum_state["id"] += 1
    if tur is not None:
        durum_state["tur"] = tur
    if ifade is not None:
        durum_state["ifade"] = ifade
    if metin is not None:
        durum_state["metin"] = metin
    if ses_pcm is not None and len(ses_pcm) > 0:
        durum_state["bekleyen_pcm"] = ses_pcm
        durum_state["ses_var"] = True
    else:
        durum_state["bekleyen_pcm"] = b""
        durum_state["ses_var"] = False


def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def metni_pcm_yap(metin: str, max_pcm: int = 524288) -> bytes:
    try:
        from gtts import gTTS

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as mp3_f:
            mp3_yol = mp3_f.name
        pcm_yol = mp3_yol + ".pcm"

        tts = gTTS(text=metin, lang="tr")
        tts.save(mp3_yol)

        cmd = [
            "ffmpeg", "-y", "-i", mp3_yol,
            "-f", "s16le", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1", pcm_yol,
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)

        pcm_veri = b""
        if os.path.exists(pcm_yol):
            with open(pcm_yol, "rb") as f:
                pcm_veri = f.read()

        for yol in (mp3_yol, pcm_yol):
            if os.path.exists(yol):
                os.remove(yol)

        if max_pcm > 0 and len(pcm_veri) > max_pcm:
            pcm_veri = pcm_veri[: (max_pcm & ~1)]
        return pcm_veri
    except Exception:
        return b""


async def gemini_sesli_yanitla(wav_bytes: bytes) -> str:
    if not GEMINI_API_KEY:
        return "Sunucuda Gemini API anahtari tanimli degil."

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    b64_audio = base64.b64encode(wav_bytes).decode("ascii")

    payload = {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "Sen Sentio adinda akilli kapi zili ve ev asistani robotsun. "
                        "Kullanicinin sesli sorusuna Turkce, dogal, samimi ve en fazla 2 kisa cumleyle net yanit ver. "
                        "Markdown, yildiz veya emoji kullanma."
                    )
                }
            ]
        },
        "contents": [
            {
                "parts": [
                    {"inlineData": {"mimeType": "audio/wav", "data": b64_audio}},
                    {"text": "Bu ses kaydindaki soruyu veya istegi yanitla."},
                ]
            }
        ],
    }

    def _istek_gonder() -> str:
        govde = json.dumps(payload).encode("utf-8")
        istek = urllib.request.Request(
            url,
            data=govde,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(istek, timeout=25) as yanit:
            if yanit.status != 200:
                return "Su an yanit olusturamiyorum, tekrar dener misin?"
            data = json.loads(yanit.read().decode("utf-8"))
            adaylar = data.get("candidates", [])
            if not adaylar:
                return "Sesini tam anlayamadim, tekrar soyler misin?"
            parcalar = adaylar[0].get("content", {}).get("parts", [])
            cevap = "".join(p.get("text", "") for p in parcalar).strip()
            return cevap if cevap else "Sesini tam anlayamadim, tekrar soyler misin?"

    try:
        return await asyncio.to_thread(_istek_gonder)
    except Exception:
        return "Baglanti gecikti, lutfen tekrar sor."


@app.get("/durum")
async def durum_getir():
    return {
        "id": durum_state["id"],
        "saat": tr_saat(),
        "tur": durum_state["tur"],
        "ifade": durum_state["ifade"],
        "metin": durum_state["metin"],
        "ses_var": durum_state["ses_var"],
    }


@app.get("/ses-pcm")
async def ses_pcm_getir(x_max_pcm: int = Header(default=524288)):
    pcm = durum_state["bekleyen_pcm"]
    durum_state["bekleyen_pcm"] = b""
    durum_state["ses_var"] = False

    if not pcm:
        return Response(status_code=204)

    if x_max_pcm > 0 and len(pcm) > x_max_pcm:
        pcm = pcm[: (x_max_pcm & ~1)]

    return Response(
        content=pcm,
        media_type="application/octet-stream",
        headers={
            "x-sample-rate": "16000",
            "X-Reply-Text": ascii_temizle(durum_state["metin"]),
            "Content-Length": str(len(pcm)),
        },
    )


@app.post("/zil")
async def kapi_zili_bildir():
    durum_state["son_olay_zamani"] = tr_tam_zaman()
    hareket_ekle("Kapı zili çaldı")
    durum_guncelle(
        tur="ZIL",
        ifade="MUTLU",
        metin=f"Kapida misafir var! ({durum_state['son_olay_zamani']})",
    )
    return {"ok": True, "tur": "ZIL", "saat": durum_state["son_olay_zamani"]}


@app.post("/acil")
async def acil_durum_bildir():
    durum_state["son_olay_zamani"] = tr_tam_zaman()
    hareket_ekle("ACİL DURUM yardım çağrısı!")
    durum_guncelle(
        tur="ACIL",
        ifade="NORMAL",
        metin=f"ACIL DURUM YARDIM CAGRISI! ({durum_state['son_olay_zamani']})",
    )
    return {"ok": True, "tur": "ACIL", "saat": durum_state["son_olay_zamani"]}


@app.post("/sesli-sor")
async def sesli_sor(request: Request, x_max_pcm: int = Header(default=524288)):
    ham_pcm = await request.body()
    if len(ham_pcm) < 1600:
        return JSONResponse({"metin": "Ses cok kisa, tusa basili tutup tekrar konus."})

    wav_veri = pcm_to_wav(ham_pcm, 16000)
    cevap = await gemini_sesli_yanitla(wav_veri)
    hareket_ekle(f"Sesli Asistan: {cevap[:60]}")

    durum_state["tur"] = "HAZIR"
    durum_state["ifade"] = "NORMAL"
    durum_state["metin"] = "Dinlemek icin tusa basili tutun"

    yanit_pcm = metni_pcm_yap(cevap, max_pcm=x_max_pcm)
    if yanit_pcm:
        return Response(
            content=yanit_pcm,
            media_type="application/octet-stream",
            headers={
                "x-sample-rate": "16000",
                "X-Reply-Text": ascii_temizle(cevap),
                "Content-Length": str(len(yanit_pcm)),
            },
        )

    return JSONResponse({"metin": cevap})


@app.post("/kamera-yukle")
async def kamera_yukle(request: Request):
    veri = await request.body()
    if not veri:
        return {"ok": False, "hata": "Bos goruntu"}
    kamera_state["jpeg"] = veri
    kamera_state["saat"] = tr_tam_zaman()
    kamera_state["istek"] = False
    hareket_ekle("Kapı kamerası görüntü yakaladı")
    return {"ok": True, "boyut": len(veri), "saat": kamera_state["saat"]}


@app.get("/son-fotograf")
async def son_fotograf():
    if not kamera_state["jpeg"]:
        return Response(status_code=404)
    return Response(
        content=kamera_state["jpeg"],
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/kamera-istek")
async def kamera_istek_olustur():
    kamera_state["istek"] = True
    return {"ok": True, "istek": True}


@app.get("/kamera-istek")
async def kamera_istek_durum():
    return {"istek": kamera_state["istek"], "son_saat": kamera_state["saat"]}


@app.post("/panel-sifirla")
async def panel_sifirla():
    durum_guncelle(
        tur="HAZIR",
        ifade="NORMAL",
        metin="Dinlemek icin tusa basili tutun",
    )
    return {"ok": True}


@app.post("/panel-mesaj")
async def panel_mesaj_gonder(request: Request):
    veri = await request.json()
    metin = str(veri.get("metin", "")).strip()
    if not metin:
        return {"ok": False}
    hareket_ekle(f"Panel Mesajı: {metin[:50]}")
    pcm = metni_pcm_yap(metin)
    durum_guncelle(tur="HAZIR", ifade="MUTLU", metin=metin, ses_pcm=pcm)
    return {"ok": True}


@app.get("/panel-durum")
async def panel_durum():
    return {
        "saat": tr_tam_zaman(),
        "tur": durum_state["tur"],
        "metin": durum_state["metin"],
        "olay_saat": durum_state["son_olay_zamani"],
        "foto_var": len(kamera_state["jpeg"]) > 0,
        "foto_saat": kamera_state["saat"],
        "hareketler": durum_state["hareketler"],
    }


@app.get("/", response_class=HTMLResponse)
async def ana_sayfa():
    return """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Sentio Akilli Kapi Zili</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; margin: 0; padding: 18px; }
  .wrap { max-width: 680px; margin: 0 auto; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 16px; margin-bottom: 16px; }
  .row { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
  .badge { padding: 6px 12px; border-radius: 999px; font-weight: 700; font-size: 13px; background: #1f6feb; }
  .badge.ZIL { background: #d29922; color: #000; }
  .badge.ACIL { background: #da3633; color: #fff; }
  .badge.HAZIR { background: #238636; color: #fff; }
  img { width: 100%; border-radius: 8px; background: #010409; min-height: 240px; object-fit: contain; margin-top: 10px; }
  button { background: #238636; color: #fff; border: none; padding: 10px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; }
  button.sec { background: #30363d; }
  input { flex: 1; padding: 10px; border-radius: 8px; border: 1px solid #30363d; background: #0d1117; color: #fff; }
  ul.log { list-style: none; padding: 0; margin: 8px 0 0 0; font-size: 13px; color: #c9d1d9; }
  ul.log li { padding: 6px 0; border-bottom: 1px solid #21262d; }
  ul.log li:last-child { border-bottom: none; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="row">
      <h2 style="margin:0">Sentio Akilli Kapi Zili</h2>
      <span id="durumBadge" class="badge HAZIR">HAZIR</span>
    </div>
    <p id="durumMetin" style="color:#8b949e;margin:10px 0">Yukleniyor...</p>
    <div class="row">
      <button class="sec" onclick="sifirla()">Uyariyi Sifirla</button>
      <span id="saatBilgi" style="font-size:13px;color:#8b949e"></span>
    </div>
  </div>

  <div class="card">
    <h3 style="margin-top:0">Son Hareketler</h3>
    <ul id="hareketListe" class="log"><li>Henuz hareket yok</li></ul>
  </div>

  <div class="card">
    <div class="row">
      <h3 style="margin:0">Kapi Kamerasi</h3>
      <button onclick="fotoIste()">Anlik Fotograf Cek</button>
    </div>
    <p id="fotoSaat" style="font-size:13px;color:#8b949e;margin:6px 0">Henuz fotograf yok</p>
    <img id="kamImg" src="/son-fotograf" onerror="this.style.opacity=0.25" onload="this.style.opacity=1" />
  </div>

  <div class="card">
    <h3 style="margin-top:0">Ic Uniteye Sesli Mesaj Gonder</h3>
    <div class="row">
      <input id="msgInput" placeholder="Ornek: Kargoyu kapiya birakabilirsiniz" />
      <button onclick="mesajGonder()">Gonder</button>
    </div>
  </div>
</div>
<script>
let sonFotoSaat = "";
async function yenile() {
  const r = await fetch('/panel-durum');
  const d = await r.json();
  const b = document.getElementById('durumBadge');
  b.textContent = d.tur;
  b.className = 'badge ' + d.tur;
  document.getElementById('durumMetin').textContent = d.metin;
  document.getElementById('saatBilgi').textContent = 'Sunucu Saati: ' + d.saat;
  const ul = document.getElementById('hareketListe');
  if (d.hareketler && d.hareketler.length > 0) {
    ul.innerHTML = d.hareketler.map(x => '<li>' + x + '</li>').join('');
  }
  if (d.foto_var && d.foto_saat !== sonFotoSaat) {
    sonFotoSaat = d.foto_saat;
    document.getElementById('fotoSaat').textContent = 'Son Cekim: ' + d.foto_saat;
    document.getElementById('kamImg').src = '/son-fotograf?t=' + Date.now();
  }
}
async function fotoIste() {
  await fetch('/kamera-istek', { method: 'POST' });
  document.getElementById('fotoSaat').textContent = 'Kameraya komut gonderildi, bekleniyor...';
}
async function sifirla() {
  await fetch('/panel-sifirla', { method: 'POST' });
  yenile();
}
async function mesajGonder() {
  const inp = document.getElementById('msgInput');
  if (!inp.value.trim()) return;
  await fetch('/panel-mesaj', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ metin: inp.value })
  });
  inp.value = '';
  yenile();
}
setInterval(yenile, 1000);
yenile();
</script>
</body>
</html>"""
