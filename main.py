import asyncio
import io
import json
import os
import shutil
import subprocess
import tempfile
import unicodedata
import wave
from datetime import datetime, timedelta, timezone

import edge_tts
from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

app = FastAPI(title="Sentio Akilli Kapi Zili")

# ==================== ORTAM DEGISKENLERI ====================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
ENV_MODEL = os.environ.get("GEMINI_MODEL", "").strip()

# Emekliye ayrilan modelleri otomatik filtrele, guncel 3.x modellerini sirayla dene
EMEKLI_MODELLER = {
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
}

ADAY_MODELLER = []
for m in [
    ENV_MODEL,
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
]:
    if m and m not in EMEKLI_MODELLER and m not in ADAY_MODELLER:
        ADAY_MODELLER.append(m)

AKTIF_MODEL = ADAY_MODELLER[0]
TTS_SES_ADI = os.environ.get("TTS_VOICE", "tr-TR-AhmetNeural").strip()

TR_TZ = timezone(timedelta(hours=3))


def tr_saat() -> str:
    return datetime.now(TR_TZ).strftime("%H:%M")


def tr_tam_zaman() -> str:
    return datetime.now(TR_TZ).strftime("%d.%m.%Y %H:%M:%S")


def ascii_temizle(metin: str) -> str:
    donusum = str.maketrans("çÇğĞıİöÖşŞüÜ", "cCgGiIoOsSuU")
    temiz = metin.translate(donusum)
    temiz = unicodedata.normalize("NFKD", temiz).encode("ascii", "ignore").decode("ascii")
    return " ".join(temiz.split())[:180]


# ==================== SISTEM DURUMU VE HAREKET GECMISI ====================
durum_state = {
    "id": 1,
    "tur": "HAZIR",       # HAZIR | ZIL | ACIL | NORMAL
    "ifade": "NORMAL",    # NORMAL | MUTLU | UYKU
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


def hareket_ekle(tur: str, aciklama: str):
    durum_state["hareketler"].insert(
        0,
        {
            "zaman": tr_tam_zaman(),
            "tur": tur,
            "aciklama": aciklama,
        },
    )
    del durum_state["hareketler"][30:]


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


# ==================== SES DONUSUMU (EDGE-TTS + PYAV) ====================
def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def mp3_to_pcm_pyav(mp3_yol: str) -> bytes:
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    out_buf = bytearray()
    with av.open(mp3_yol) as container:
        for frame in container.decode(audio=0):
            resampled = resampler.resample(frame)
            if not isinstance(resampled, list):
                resampled = [resampled] if resampled is not None else []
            for r_frame in resampled:
                out_buf.extend(bytes(r_frame.planes[0]))

        flushed = resampler.resample(None)
        if flushed:
            if not isinstance(flushed, list):
                flushed = [flushed]
            for r_frame in flushed:
                out_buf.extend(bytes(r_frame.planes[0]))
    return bytes(out_buf)


async def metni_pcm_yap(metin: str, max_pcm: int = 524288) -> bytes:
    """Metni once Edge-TTS (noron ses) ile, hata olursa gTTS ile 16kHz mono PCM yapar."""
    mp3_yol = ""
    pcm_yol = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as mp3_f:
            mp3_yol = mp3_f.name
        pcm_yol = mp3_yol + ".pcm"

        mp3_olustu = False
        try:
            communicate = edge_tts.Communicate(metin, TTS_SES_ADI)
            await asyncio.wait_for(communicate.save(mp3_yol), timeout=12.0)
            mp3_olustu = os.path.exists(mp3_yol) and os.path.getsize(mp3_yol) > 100
        except Exception as edge_err:
            print(f"[EDGE-TTS YEDEK] {edge_err}")

        if not mp3_olustu:
            def _gtts_kaydet():
                from gtts import gTTS
                tts = gTTS(text=metin, lang="tr")
                tts.save(mp3_yol)

            await asyncio.to_thread(_gtts_kaydet)

        pcm_veri = b""
        if shutil.which("ffmpeg"):
            cmd = [
                "ffmpeg", "-y", "-i", mp3_yol,
                "-f", "s16le", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1", pcm_yol,
            ]
            await asyncio.to_thread(
                subprocess.run,
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            if os.path.exists(pcm_yol):
                with open(pcm_yol, "rb") as f:
                    pcm_veri = f.read()

        if not pcm_veri:
            pcm_veri = await asyncio.to_thread(mp3_to_pcm_pyav, mp3_yol)

        if max_pcm > 0 and len(pcm_veri) > max_pcm:
            pcm_veri = pcm_veri[: (max_pcm & ~1)]
        return pcm_veri
    except Exception as e:
        print(f"[TTS HATA] {e}")
        return b""
    finally:
        for yol in (mp3_yol, pcm_yol):
            if yol and os.path.exists(yol):
                try:
                    os.remove(yol)
                except OSError:
                    pass


# ==================== GEMINI YAPILANDIRILMIS KOMUT + SES MOTORU ====================
class SentioKomutYaniti(BaseModel):
    cevap: str
    komut: str


def komutu_uygula(komut: str):
    k = (komut or "YOK").strip().upper()
    if k == "FOTO_CEK":
        kamera_state["istek"] = True
        hareket_ekle("KOMUT", "Sesli komutla kapı kamerasından fotoğraf istendi")
    elif k == "MOD_UYKU":
        durum_guncelle(tur="HAZIR", ifade="UYKU", metin="Uyku modu aktif")
        hareket_ekle("KOMUT", "Sesli komutla UYKU moduna geçildi")
    elif k == "MOD_MUTLU":
        durum_guncelle(tur="HAZIR", ifade="MUTLU", metin="Hos geldiniz!")
        hareket_ekle("KOMUT", "Sesli komutla MUTLU / Karşılama moduna geçildi")
    elif k == "MOD_NORMAL":
        durum_guncelle(tur="HAZIR", ifade="NORMAL", metin="Dinlemek icin tusa basili tutun")
        hareket_ekle("KOMUT", "Sesli komutla NORMAL moda dönüldü")
    elif k == "ZIL_CAL":
        durum_state["son_olay_zamani"] = tr_tam_zaman()
        durum_guncelle(tur="ZIL", ifade="MUTLU", metin=f"Kapida misafir var! ({tr_saat()})")
        hareket_ekle("KOMUT", "Sesli komutla kapı zili tetiklendi")
    elif k == "ACIL_DURUM":
        durum_state["son_olay_zamani"] = tr_tam_zaman()
        durum_guncelle(tur="ACIL", ifade="NORMAL", metin=f"ACIL DURUM YARDIM CAGRISI! ({tr_saat()})")
        hareket_ekle("KOMUT", "Sesli komutla ACİL DURUM tetiklendi!")
    elif k == "SIFIRLA":
        durum_guncelle(tur="HAZIR", ifade="NORMAL", metin="Dinlemek icin tusa basili tutun")
        hareket_ekle("KOMUT", "Sesli komutla uyarılar sıfırlandı")


async def gemini_sesli_yanitla(wav_bytes: bytes) -> tuple[str, str]:
    global AKTIF_MODEL

    if not GEMINI_API_KEY:
        return "Render ayarlarinda GEMINI_API_KEY tanimli degil.", "YOK"

    sistem_talimati = (
        f"Sen Sentio adinda akilli kapi zili ve ev asistani robotsun. Su anki tarih ve saat: {tr_tam_zaman()}. "
        "Kullanicinin ses kaydini dinle ve hem Turkce dogal sesli yanit uret hem de gerekiyorsa sistem komutunu sec. "
        "cevap alanina en fazla 2 kisa, net cumle yaz; markdown, yildiz veya emoji kullanma. "
        "komut alanina sadece su degerlerden birini yaz: "
        "FOTO_CEK (kapiya bak, fotograf cek, kim gelmis, kamerayi ac denirse), "
        "MOD_UYKU (uyku moduna gec, uyu, iyi geceler denirse), "
        "MOD_MUTLU (mutlu ol, gulumse, karsilama modunu ac denirse), "
        "MOD_NORMAL (normal moda don, uyan, hazir ol denirse), "
        "ZIL_CAL (zili cal, kapi zilini test et denirse), "
        "ACIL_DURUM (acil durum baslat, yardim cagir denirse), "
        "SIFIRLA (alarmi kapat, uyariyi sustur, sifirla denirse), "
        "YOK (diger tum soru ve sohbetler icin)."
    )

    def _istek_gonder() -> tuple[str, str]:
        global AKTIF_MODEL
        client = genai.Client(api_key=GEMINI_API_KEY)
        ses_parcasi = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")

        son_hata = None
        for model_adi in ADAY_MODELLER:
            try:
                yanit = client.models.generate_content(
                    model=model_adi,
                    contents=[ses_parcasi, "Ses kaydindaki komutu veya soruyu isle."],
                    config=types.GenerateContentConfig(
                        system_instruction=sistem_talimati,
                        response_mime_type="application/json",
                        response_schema=SentioKomutYaniti,
                        temperature=0.4,
                    ),
                )
                AKTIF_MODEL = model_adi
                ham = (yanit.text or "").strip()
                veri = json.loads(ham)
                cevap = str(veri.get("cevap", "")).strip() or "Anlasildi."
                komut = str(veri.get("komut", "YOK")).strip().upper()
                return cevap, komut
            except Exception as e:
                son_hata = e
                hata_str = str(e)
                if "404" in hata_str or "NOT_FOUND" in hata_str or "not found" in hata_str.lower():
                    print(f"[MODEL ATLANDI] {model_adi} bulunamadi, sonraki deneniyor...")
                    continue
                raise

        if son_hata:
            raise son_hata
        return "Sesini tam anlayamadim, tekrar soyler misin?", "YOK"

    try:
        return await asyncio.wait_for(asyncio.to_thread(_istek_gonder), timeout=25.0)
    except asyncio.TimeoutError:
        return "Yapay zeka yaniti gecikti, tekrar dener misin?", "YOK"
    except Exception as e:
        hata_metni = str(e)
        print(f"[GEMINI HATA] {hata_metni}")
        if "API_KEY_INVALID" in hata_metni or "403" in hata_metni or "API key" in hata_metni:
            return "Gemini API anahtari gecersiz gorunuyor, kontrol et.", "YOK"
        if "429" in hata_metni or "RESOURCE_EXHAUSTED" in hata_metni or "quota" in hata_metni.lower():
            return "Gemini kullanim kotasi doldu, biraz sonra tekrar dene.", "YOK"
        return "Yapay zeka baglantisinda sorun olustu, tekrar sor.", "YOK"


# ==================== ESP32-S3 UC NOKTALARI ====================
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
    hareket_ekle("ZIL", "Kapı zili çaldı (Dış ünite)")
    durum_guncelle(
        tur="ZIL",
        ifade="MUTLU",
        metin=f"Kapida misafir var! ({tr_saat()})",
    )
    return {"ok": True, "tur": "ZIL", "saat": durum_state["son_olay_zamani"]}


@app.post("/acil")
async def acil_durum_bildir():
    durum_state["son_olay_zamani"] = tr_tam_zaman()
    hareket_ekle("ACIL", "ACİL DURUM yardım çağrısı tetiklendi!")
    durum_guncelle(
        tur="ACIL",
        ifade="NORMAL",
        metin=f"ACIL DURUM YARDIM CAGRISI! ({tr_saat()})",
    )
    return {"ok": True, "tur": "ACIL", "saat": durum_state["son_olay_zamani"]}


@app.post("/sesli-sor")
async def sesli_sor(request: Request, x_max_pcm: int = Header(default=524288)):
    ham_pcm = await request.body()
    if len(ham_pcm) < 1600:
        return JSONResponse({"metin": "Ses cok kisa, tusa basili tutup tekrar konus."})

    wav_veri = pcm_to_wav(ham_pcm, 16000)
    cevap, komut = await gemini_sesli_yanitla(wav_veri)

    if komut and komut != "YOK":
        komutu_uygula(komut)
        hareket_ekle("AI", f"[{komut}] {cevap}")
    else:
        hareket_ekle("AI", f"Sesli Asistan: {cevap}")
        durum_state["tur"] = "HAZIR"
        durum_state["ifade"] = "NORMAL"
        durum_state["metin"] = "Dinlemek icin tusa basili tutun"

    yanit_pcm = await metni_pcm_yap(cevap, max_pcm=x_max_pcm)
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


# ==================== ESP32-CAM UC NOKTALARI ====================
@app.post("/kamera-yukle")
async def kamera_yukle(request: Request):
    veri = await request.body()
    if not veri:
        return {"ok": False, "hata": "Bos goruntu"}
    kamera_state["jpeg"] = veri
    kamera_state["saat"] = tr_tam_zaman()
    kamera_state["istek"] = False
    hareket_ekle("KAMERA", f"Kapı kamerası fotoğraf çekti ({len(veri) // 1024} KB)")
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
    hareket_ekle("PANEL", "Web panelinden anlık fotoğraf istendi")
    return {"ok": True, "istek": True}


@app.get("/kamera-istek")
async def kamera_istek_durum():
    return {"istek": kamera_state["istek"], "son_saat": kamera_state["saat"]}


# ==================== WEB KONTROL PANELI UC NOKTALARI ====================
@app.post("/panel-sifirla")
async def panel_sifirla():
    durum_guncelle(
        tur="HAZIR",
        ifade="NORMAL",
        metin="Dinlemek icin tusa basili tutun",
    )
    return {"ok": True}


@app.post("/panel-ifade")
async def panel_ifade_ayarla(request: Request):
    veri = await request.json()
    yeni_ifade = str(veri.get("ifade", "NORMAL")).upper()
    yeni_tur = str(veri.get("tur", "HAZIR")).upper()
    metin = str(veri.get("metin", "")).strip() or "Dinlemek icin tusa basili tutun"

    hareket_ekle("MOD", f"Ekran modu değiştirildi: {yeni_tur} / {yeni_ifade}")
    durum_guncelle(tur=yeni_tur, ifade=yeni_ifade, metin=metin)
    return {"ok": True}


@app.post("/panel-mesaj")
async def panel_mesaj_gonder(request: Request):
    veri = await request.json()
    metin = str(veri.get("metin", "")).strip()
    if not metin:
        return {"ok": False}
    hareket_ekle("DUYURU", f"Sesli duyuru gönderildi: \"{metin}\"")
    pcm = await metni_pcm_yap(metin)
    durum_guncelle(tur="HAZIR", ifade="MUTLU", metin=metin, ses_pcm=pcm)
    return {"ok": True, "ses_bayt": len(pcm)}


@app.post("/panel-hareket-temizle")
async def panel_hareket_temizle():
    durum_state["hareketler"].clear()
    return {"ok": True}


@app.get("/panel-durum")
async def panel_durum():
    return {
        "saat": tr_tam_zaman(),
        "tur": durum_state["tur"],
        "ifade": durum_state["ifade"],
        "metin": durum_state["metin"],
        "olay_saat": durum_state["son_olay_zamani"],
        "foto_var": len(kamera_state["jpeg"]) > 0,
        "foto_saat": kamera_state["saat"],
        "api_hazir": bool(GEMINI_API_KEY),
        "model": AKTIF_MODEL,
        "hareketler": durum_state["hareketler"],
    }


@app.get("/", response_class=HTMLResponse)
async def ana_sayfa():
    return """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Sentio Akıllı Kapı Zili &amp; Ev Asistanı</title>
<style>
  :root {
    --bg: #0b0f17;
    --card: #131926;
    --card-2: #192132;
    --border: #263044;
    --text: #e6edf7;
    --muted: #8b98b0;
    --cyan: #06b6d4;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    margin: 0;
    padding: 16px;
  }
  .container { max-width: 1080px; margin: 0 auto; }
  .topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 16px;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-dot {
    width: 12px; height: 12px; border-radius: 50%;
    background: var(--cyan); box-shadow: 0 0 12px var(--cyan);
  }
  .brand h1 { font-size: 18px; margin: 0; letter-spacing: 0.3px; }
  .status-group { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .pill {
    padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 700;
    background: var(--card-2); border: 1px solid var(--border); color: var(--muted);
  }
  .pill.HAZIR { background: rgba(16,185,129,0.15); color: #34d399; border-color: rgba(16,185,129,0.4); }
  .pill.ZIL { background: rgba(245,158,11,0.18); color: #fbbf24; border-color: rgba(245,158,11,0.5); }
  .pill.ACIL { background: rgba(239,68,68,0.2); color: #f87171; border-color: rgba(239,68,68,0.5); }
  .pill.ai-ok { color: #38bdf8; border-color: rgba(56,189,248,0.35); }
  .pill.ai-err { color: #f87171; border-color: rgba(248,113,113,0.45); }

  .grid {
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 16px;
  }
  @media (max-width: 820px) {
    .grid { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 16px;
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
  }
  .card-head h2 { font-size: 15px; margin: 0; color: #f1f5f9; }
  .sub { font-size: 12px; color: var(--muted); }

  .cam-box {
    position: relative;
    background: #070a10;
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    min-height: 260px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .cam-box img {
    width: 100%;
    max-height: 360px;
    object-fit: contain;
    display: block;
  }
  .cam-empty {
    position: absolute;
    color: var(--muted);
    font-size: 13px;
    text-align: center;
    padding: 20px;
  }

  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; }
  button {
    background: var(--card-2);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 9px 13px;
    border-radius: 9px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: 0.15s ease;
  }
  button:hover { border-color: var(--cyan); background: #1e293b; }
  button.primary { background: #0284c7; border-color: #0369a1; color: #fff; }
  button.primary:hover { background: #0369a1; }
  button.success { background: #059669; border-color: #047857; color: #fff; }
  button.success:hover { background: #047857; }
  button.danger { background: rgba(239,68,68,0.16); border-color: rgba(239,68,68,0.45); color: #fca5a5; }
  button.danger:hover { background: rgba(239,68,68,0.28); }
  button.sm { padding: 6px 10px; font-size: 12px; }

  .input-group { display: flex; gap: 8px; margin-bottom: 10px; }
  input {
    flex: 1;
    background: #0b0f17;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 10px 12px;
    color: var(--text);
    font-size: 13px;
  }
  input:focus { outline: none; border-color: var(--cyan); }

  .active-msg {
    background: var(--card-2);
    border-left: 3px solid var(--cyan);
    padding: 10px 12px;
    border-radius: 8px;
    font-size: 13px;
    margin-bottom: 12px;
    color: #dbeafe;
  }

  .log-list {
    list-style: none;
    padding: 0;
    margin: 0;
    max-height: 440px;
    overflow-y: auto;
  }
  .log-item {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 10px 0;
    border-bottom: 1px solid var(--border);
    font-size: 13px;
  }
  .log-item:last-child { border-bottom: none; }
  .tag {
    font-size: 10px;
    font-weight: 700;
    padding: 3px 7px;
    border-radius: 6px;
    min-width: 62px;
    text-align: center;
    background: #1e293b;
    color: #94a3b8;
  }
  .tag.ZIL { background: rgba(245,158,11,0.2); color: #fbbf24; }
  .tag.ACIL { background: rgba(239,68,68,0.2); color: #f87171; }
  .tag.AI { background: rgba(6,182,212,0.2); color: #22d3ee; }
  .tag.KOMUT { background: rgba(168,85,247,0.22); color: #c084fc; }
  .tag.KAMERA { background: rgba(59,130,246,0.2); color: #60a5fa; }
  .tag.DUYURU { background: rgba(16,185,129,0.2); color: #34d399; }
  .log-body { flex: 1; }
  .log-time { font-size: 11px; color: var(--muted); margin-top: 2px; }
</style>
</head>
<body>
<div class="container">
  <div class="topbar">
    <div class="brand">
      <div class="brand-dot"></div>
      <div>
        <h1>SENTIO Kontrol Merkezi</h1>
        <div class="sub" id="saatBilgi">Sunucu saati yükleniyor...</div>
      </div>
    </div>
    <div class="status-group">
      <span id="aiBadge" class="pill ai-ok">AI: Kontrol ediliyor</span>
      <span id="durumBadge" class="pill HAZIR">HAZIR</span>
    </div>
  </div>

  <div class="grid">
    <div>
      <div class="card">
        <div class="card-head">
          <div>
            <h2>Canlı Kapı Kamerası</h2>
            <div class="sub" id="fotoSaat">Henüz görüntü alınmadı</div>
          </div>
          <div class="btn-row">
            <button class="primary sm" onclick="fotoIste()">Anlık Fotoğraf Çek</button>
            <a href="/son-fotograf" target="_blank" style="text-decoration:none">
              <button class="sm" type="button">Tam Boy Aç</button>
            </a>
          </div>
        </div>
        <div class="cam-box">
          <div class="cam-empty" id="camEmpty">Zile basıldığında veya fotoğraf istendiğinde görüntü burada görünür.</div>
          <img id="kamImg" src="/son-fotograf"
               onload="this.style.display='block'; document.getElementById('camEmpty').style.display='none';"
               onerror="this.style.display='none'; document.getElementById('camEmpty').style.display='block';" />
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>İç Üniteye Sesli Duyuru Gönder</h2>
          <button class="sm" onclick="hizliMesaj('Sentio ses sistemi aktif ve hazır.')">Hoparlör Testi</button>
        </div>
        <div class="input-group">
          <input id="msgInput" placeholder="Örn: Kargoyu kapının önüne bırakabilirsiniz..." onkeydown="if(event.key==='Enter') mesajGonder()" />
          <button class="success" onclick="mesajGonder()">Seslendir</button>
        </div>
        <div class="btn-row">
          <button class="sm" onclick="hizliMesaj('Hoş geldiniz, hemen kapıyı açıyorum.')">Hoş geldiniz</button>
          <button class="sm" onclick="hizliMesaj('Kargoyu kapının önüne bırakabilirsiniz, teşekkürler.')">Kargoyu bırakın</button>
          <button class="sm" onclick="hizliMesaj('Şu an müsait değilim, lütfen daha sonra tekrar geliniz.')">Müsait değilim</button>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Sentio Robot Yüzü &amp; Durum Kontrolü</h2>
          <button class="sm" onclick="sifirla()">Uyarıyı Sıfırla</button>
        </div>
        <div class="active-msg" id="durumMetin">Sistem durumu yükleniyor...</div>
        <div class="btn-row">
          <button class="sm" onclick="modAyarla('HAZIR','NORMAL','Dinlemek icin tusa basili tutun')">Normal Yüz</button>
          <button class="sm" onclick="modAyarla('HAZIR','MUTLU','Hos geldiniz!')">Misafir Karşılama</button>
          <button class="sm" onclick="modAyarla('HAZIR','UYKU','Uyku modu aktif')">Uyku Modu</button>
          <button class="sm danger" onclick="modAyarla('ACIL','NORMAL','ACIL DURUM YARDIM CAGRISI!')">Acil Durum Ekranı</button>
        </div>
      </div>
    </div>

    <div>
      <div class="card">
        <div class="card-head">
          <div>
            <h2>Son Hareketler</h2>
            <div class="sub">Zil, kamera, sesli komut ve panel kayıtları</div>
          </div>
          <button class="sm danger" onclick="hareketTemizle()">Temizle</button>
        </div>
        <ul id="hareketListe" class="log-list">
          <li class="log-item"><span class="sub">Henüz hareket kaydı bulunmuyor.</span></li>
        </ul>
      </div>
    </div>
  </div>
</div>

<script>
let sonFotoSaat = "";

async function yenile() {
  try {
    const r = await fetch('/panel-durum');
    const d = await r.json();

    const badge = document.getElementById('durumBadge');
    badge.textContent = d.tur + ' (' + d.ifade + ')';
    badge.className = 'pill ' + d.tur;

    const aiBadge = document.getElementById('aiBadge');
    if (d.api_hazir) {
      aiBadge.textContent = 'AI Hazır (' + d.model + ')';
      aiBadge.className = 'pill ai-ok';
    } else {
      aiBadge.textContent = 'AI Anahtarı Eksik!';
      aiBadge.className = 'pill ai-err';
    }

    document.getElementById('saatBilgi').textContent = 'Sunucu Saati: ' + d.saat;
    document.getElementById('durumMetin').textContent = 'Ekran Mesajı: ' + d.metin;

    const ul = document.getElementById('hareketListe');
    if (d.hareketler && d.hareketler.length > 0) {
      ul.innerHTML = d.hareketler.map(h => `
        <li class="log-item">
          <span class="tag ${h.tur}">${h.tur}</span>
          <div class="log-body">
            <div>${h.aciklama}</div>
            <div class="log-time">${h.zaman}</div>
          </div>
        </li>
      `).join('');
    } else {
      ul.innerHTML = '<li class="log-item"><span class="sub">Henüz hareket kaydı bulunmuyor.</span></li>';
    }

    if (d.foto_var && d.foto_saat !== sonFotoSaat) {
      sonFotoSaat = d.foto_saat;
      document.getElementById('fotoSaat').textContent = 'Son Çekim: ' + d.foto_saat;
      document.getElementById('kamImg').src = '/son-fotograf?t=' + Date.now();
    }
  } catch (e) {}
}

async function fotoIste() {
  await fetch('/kamera-istek', { method: 'POST' });
  document.getElementById('fotoSaat').textContent = 'Kameraya çekim komutu gönderildi, bekleniyor...';
  yenile();
}

async function sifirla() {
  await fetch('/panel-sifirla', { method: 'POST' });
  yenile();
}

async function modAyarla(tur, ifade, metin) {
  await fetch('/panel-ifade', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tur, ifade, metin })
  });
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

async function hizliMesaj(metin) {
  await fetch('/panel-mesaj', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ metin })
  });
  yenile();
}

async function hareketTemizle() {
  await fetch('/panel-hareket-temizle', { method: 'POST' });
  yenile();
}

setInterval(yenile, 1500);
yenile();
</script>
</body>
</html>"""
