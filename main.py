import asyncio
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from datetime import datetime, timedelta, timezone

import av
import edge_tts
import numpy as np
from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

app = FastAPI(title="Sentio Akilli Kapi Zili")

# ==================== ORTAM DEGISKENLERI ====================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "").strip()
ENV_MODEL = os.environ.get("GEMINI_MODEL", "").strip()

THINKING_SEVIYE = os.environ.get("GEMINI_THINKING_LEVEL", "OFF").strip().upper()

EMEKLI_MODELLER = {
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
}

ADAY_MODELLER: list[str] = []
for m in [
    ENV_MODEL,
    "gemini-2.5-flash",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
]:
    if m and m not in EMEKLI_MODELLER and m not in ADAY_MODELLER:
        ADAY_MODELLER.append(m)

AKTIF_MODEL = ADAY_MODELLER[0] if ADAY_MODELLER else "gemini-2.5-flash"
MODEL_COOLDOWN: dict[str, float] = {}
_GEMINI_KESIF_ZAMANI = 0.0

GROQ_ADAY_MODELLER: list[str] = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
_GROQ_KESIF_ZAMANI = 0.0

TTS_SES_ADI = os.environ.get("TTS_VOICE", "tr-TR-AhmetNeural").strip()
TTS_SAMPLE_RATE = 16000
VARSAYILAN_MAX_PCM = 960000  # ~30 sn (ESP32 1 MB PSRAM tamponuna tam sigar)
KARAKTER_PER_SANIYE = 20
ANLASILMADI_MESAJI = "Seni tam anlayamadım, tekrar sorar mısın?"
SUNUCU_GECIKTI_MESAJI = "Yapay zeka sunucusu şu an gecikti, biraz sonra tekrar sorar mısın?"

MAX_HAFIZA_TUR = 6
HAFIZA_SURESI_SN = 900  # 15 dakika

TR_TZ = timezone(timedelta(hours=3))


def tr_saat() -> str:
    return datetime.now(TR_TZ).strftime("%H:%M")


def tr_tam_zaman() -> str:
    return datetime.now(TR_TZ).strftime("%d.%m.%Y %H:%M:%S")


def tr_tarih_kisa() -> str:
    aylar = [
        "", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
        "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
    ]
    simdi = datetime.now(TR_TZ)
    return f"{simdi.day} {aylar[simdi.month]} {simdi.year}"


def tr_ay_yil() -> str:
    aylar = [
        "", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
        "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
    ]
    simdi = datetime.now(TR_TZ)
    return f"{aylar[simdi.month]} {simdi.year}"


def tr_tarih_uzun() -> str:
    simdi = datetime.now(TR_TZ)
    return f"{tr_tarih_kisa()}, saat {simdi.strftime('%H:%M')}"


def header_metin_kodla(metin: str) -> str:
    temiz = " ".join(metin.split())[:320]
    return urllib.parse.quote(temiz, safe=" .,!?:-_()")


def hiz_degerini_sinirla(hiz) -> float:
    try:
        v = float(hiz)
    except (TypeError, ValueError):
        return 1.0
    return max(0.25, min(2.0, round(v, 2)))


def hiz_to_edge_rate(hiz: float) -> str:
    yuzde = int(round((hiz_degerini_sinirla(hiz) - 1.0) * 100))
    return f"{yuzde:+d}%"


# ==================== SISTEM DURUMU, HAFIZA VE HAREKET GECMISI ====================
durum_state = {
    "id": 1,
    "tur": "HAZIR",
    "ifade": "NORMAL",
    "metin": "Dinlemek için tuşa basılı tutun",
    "ses_var": False,
    "bekleyen_pcm": b"",
    "tts_hiz": 1.0,
    "son_olay_zamani": "",
    "son_soru": "",
    "son_cevap": "",
    "son_hata": "",
    "son_yanit_id": 0,
    "son_yanit_pcm": b"",
    "son_yanit_metin": "",
    "aktif_istek_id": "",
    "son_kayit_ham_wav": b"",
    "son_kayit_temiz_wav": b"",
    "son_kayit_saat": "",
    "son_kayit_bilgi": "",
    "sohbet_gecmisi": [],
    "hareketler": [],
}

kamera_state = {
    "jpeg": b"",
    "saat": "",
    "istek": False,
}


def hafiza_getir() -> list[dict]:
    simdi = time.time()
    gecerli = [
        h for h in durum_state["sohbet_gecmisi"]
        if (simdi - h.get("zaman", 0.0)) <= HAFIZA_SURESI_SN
    ]
    gecerli = gecerli[-MAX_HAFIZA_TUR:]
    durum_state["sohbet_gecmisi"] = gecerli
    return list(gecerli)


def hafizaya_ekle(soru: str, cevap: str, guncel: bool = False, ana_konu: str = ""):
    s = (soru or "").strip()
    c = (cevap or "").strip()
    if not s or not c:
        return
    if c in (ANLASILMADI_MESAJI, SUNUCU_GECIKTI_MESAJI):
        return
    gecmis = hafiza_getir()
    gecmis.append({
        "soru": s[:240],
        "cevap": c[:320],
        "konu": (ana_konu or s)[:160],
        "zaman": time.time(),
        "guncel": bool(guncel),
    })
    durum_state["sohbet_gecmisi"] = gecmis[-MAX_HAFIZA_TUR:]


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


def yeni_soru_icin_temizle(istek_id: str):
    durum_state["aktif_istek_id"] = istek_id
    durum_state["bekleyen_pcm"] = b""
    durum_state["ses_var"] = False
    durum_state["son_yanit_pcm"] = b""
    durum_state["son_yanit_metin"] = ""


# ==================== SIFIR DISK I/O BELLEK ICI SES MOTORU ====================
def sabit_hisirti_temizle(samples: np.ndarray) -> np.ndarray:
    """En sessiz karelerden sabit hisirti spektrumunu olcup tum kayittan dusurur."""
    n_fft = 512
    hop = 256
    if len(samples) < n_fft * 6:
        return samples

    try:
        win = np.hanning(n_fft).astype(np.float32)
        pad_len = (hop - (len(samples) - n_fft) % hop) % hop
        padded = np.pad(samples, (0, pad_len), mode="constant")
        n_frames = 1 + (len(padded) - n_fft) // hop

        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(n_frames, n_fft),
            strides=(padded.strides[0] * hop, padded.strides[0]),
        ).copy()

        spec = np.fft.rfft(frames * win, axis=1)
        mag = np.abs(spec)
        phase = np.angle(spec)

        enerjiler = np.mean(mag * mag, axis=1)
        k = max(3, int(n_frames * 0.20))
        sessiz_idx = np.argpartition(enerjiler, k)[:k]
        gurultu_profili = np.median(mag[sessiz_idx], axis=0)

        temiz_mag = np.maximum(mag - 0.90 * gurultu_profili, 0.12 * mag)
        temiz_frames = np.fft.irfft(temiz_mag * np.exp(1j * phase), n=n_fft, axis=1).astype(np.float32)

        out = np.zeros(len(padded), dtype=np.float32)
        wsum = np.zeros(len(padded), dtype=np.float32)
        for i in range(n_frames):
            s = i * hop
            out[s:s + n_fft] += temiz_frames[i] * win
            wsum[s:s + n_fft] += win * win

        mask = wsum > 1e-6
        out[mask] /= wsum[mask]
        return out[:len(samples)]
    except Exception:
        return samples


def pcm_on_isle(pcm_bytes: bytes, sample_rate: int = 16000) -> tuple[bytes, float]:
    """Mikrofon PCM verisinden DC kaymasini, dip ugultuyu ve sabit PDM hisirtisini temizler."""
    n = len(pcm_bytes) & ~1
    if n < 1600:
        return b"", 0.0

    samples = np.frombuffer(pcm_bytes[:n], dtype="<i2").astype(np.float32)
    samples -= float(np.mean(samples))

    win = max(16, sample_rate // 100)
    if len(samples) > win:
        kernel = np.ones(win, dtype=np.float32) / float(win)
        samples = samples - np.convolve(samples, kernel, mode="same")

    samples = sabit_hisirti_temizle(samples)

    if len(samples) > 3:
        samples = np.convolve(samples, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")

    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples * samples)))

    if peak < 150.0 or rms < 25.0:
        return b"", rms

    esik = max(120.0, peak * 0.04)
    aktif = np.where(np.abs(samples) > esik)[0]
    if len(aktif) < sample_rate // 8:
        return b"", rms

    pad = int(sample_rate * 0.18)
    bas = max(0, int(aktif[0]) - pad)
    son = min(len(samples), int(aktif[-1]) + pad)
    samples = samples[bas:son]

    yeni_peak = float(np.max(np.abs(samples)))
    if yeni_peak > 80.0:
        kazanc = min(16.0, 26000.0 / yeni_peak)
        samples = np.clip(samples * kazanc, -32767.0, 32767.0)

    return samples.astype("<i2").tobytes(), rms


def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def sessizlik_kirp_pcm(pcm_bytes: bytes, esik: int = 180) -> bytes:
    n = len(pcm_bytes) & ~1
    if n < 3200:
        return pcm_bytes[:n]

    bas = 0
    while bas + 2 <= n:
        ornek = int.from_bytes(pcm_bytes[bas:bas + 2], "little", signed=True)
        if abs(ornek) > esik:
            break
        bas += 2

    son = n
    while son - 2 > bas:
        ornek = int.from_bytes(pcm_bytes[son - 2:son], "little", signed=True)
        if abs(ornek) > esik:
            break
        son -= 2

    bas = max(0, (bas - 960) & ~1)
    son = min(n, (son + 1600) & ~1)
    if son - bas < 1600:
        return pcm_bytes[:n]
    return pcm_bytes[bas:son]


def _frame_to_bytes(frame) -> bytes:
    return frame.to_ndarray().astype("<i2", copy=False).tobytes()


def mp3_bytes_to_pcm(mp3_bytes: bytes, hedef_hz: int = TTS_SAMPLE_RATE) -> bytes:
    resampler = av.AudioResampler(format="s16", layout="mono", rate=hedef_hz)
    out_buf = bytearray()

    with av.open(io.BytesIO(mp3_bytes), format="mp3") as container:
        for frame in container.decode(audio=0):
            resampled = resampler.resample(frame)
            if not isinstance(resampled, list):
                resampled = [resampled] if resampled is not None else []
            for r_frame in resampled:
                out_buf.extend(_frame_to_bytes(r_frame))

        flushed = resampler.resample(None)
        if flushed:
            if not isinstance(flushed, list):
                flushed = [flushed]
            for r_frame in flushed:
                out_buf.extend(_frame_to_bytes(r_frame))

    return sessizlik_kirp_pcm(bytes(out_buf))


def kisalt_cumle(metin: str, max_karakter: int) -> str:
    metin = (metin or "").strip()
    max_karakter = max(45, int(max_karakter))
    if len(metin) <= max_karakter:
        return metin

    kesik = metin[:max_karakter]
    sonlar = list(re.finditer(r"[.!?…](?:\s|$)", kesik))
    if sonlar and sonlar[-1].end() >= max_karakter * 0.35:
        return kesik[: sonlar[-1].end()].strip()

    son_bosluk = kesik.rfind(" ")
    if son_bosluk > max_karakter * 0.5:
        kesik = kesik[:son_bosluk]
    return kesik.rstrip(" ,;:-") + "."


def cevabi_sigdir(metin: str, max_pcm: int, hiz: float = 1.0) -> str:
    sinir_pcm = max_pcm if (max_pcm and max_pcm > 0) else VARSAYILAN_MAX_PCM
    saniye = sinir_pcm / float(TTS_SAMPLE_RATE * 2)
    hiz_carpan = hiz_degerini_sinirla(hiz)
    return kisalt_cumle(metin, int(saniye * KARAKTER_PER_SANIYE * hiz_carpan))


async def _edge_mp3_al(metin: str, hiz: float = 1.0) -> bytearray:
    mp3_buf = bytearray()
    rate_str = hiz_to_edge_rate(hiz)
    communicate = edge_tts.Communicate(metin, TTS_SES_ADI, rate=rate_str)
    async for parca in communicate.stream():
        if parca["type"] == "audio":
            mp3_buf.extend(parca["data"])
    return mp3_buf


async def metni_pcm_yap(
    metin: str,
    max_pcm: int = 0,
    istek_id: str = "",
    hiz: float | None = None,
) -> bytes:
    hedef_hiz = hiz_degerini_sinirla(durum_state["tts_hiz"] if hiz is None else hiz)
    try:
        mp3_buf = bytearray()
        deneme_hizlari = [hedef_hiz, 0.5 if hedef_hiz < 0.5 else hedef_hiz]
        for idx, d_hiz in enumerate(deneme_hizlari):
            try:
                mp3_buf = await asyncio.wait_for(_edge_mp3_al(metin, hiz=d_hiz), timeout=14.0)
                if len(mp3_buf) >= 100:
                    break
            except Exception as edge_err:
                print(f"[{istek_id}][EDGE-TTS #{idx + 1} ({d_hiz}x)] {edge_err!r}")
                mp3_buf = bytearray()

        if len(mp3_buf) < 100:
            def _gtts_ram() -> bytes:
                from gtts import gTTS
                b = io.BytesIO()
                gTTS(text=metin, lang="tr", slow=(hedef_hiz <= 0.8)).write_to_fp(b)
                return b.getvalue()

            mp3_buf = bytearray(await asyncio.wait_for(asyncio.to_thread(_gtts_ram), timeout=20.0))

        pcm_veri = await asyncio.to_thread(mp3_bytes_to_pcm, bytes(mp3_buf), TTS_SAMPLE_RATE)
        if max_pcm > 0 and len(pcm_veri) > max_pcm:
            pcm_veri = pcm_veri[: (max_pcm & ~1)]
        return pcm_veri
    except Exception as e:
        print(f"[{istek_id}][TTS HATA] {e!r}")
        return b""


# ==================== GROQ WHISPER + DINAMIK GROQ LLM ====================
WHISPER_HAYALETLER = (
    "altyazı",
    "izlediğiniz için teşekkür",
    "abone olmayı unutmayın",
    "kanalıma abone",
    "beğenmeyi unutmayın",
    "müzik",
    "alkış",
    "teşekkür ederim.",
    "merhaba sentio.",
)


def transkript_gecerli_mi(metin: str) -> bool:
    if not metin:
        return False
    t = metin.strip().lower()
    harfler = re.sub(r"[^a-zçğıöşü0-9]", "", t)
    if len(harfler) < 2:
        return False
    if any(h in t for h in WHISPER_HAYALETLER) and len(t) < 42:
        return False
    return True


async def groq_ses_coz(wav_bytes: bytes, istek_id: str = "") -> tuple[str, bool]:
    if not GROQ_API_KEY:
        return "", False

    stt_modelleri = ("whisper-large-v3", "whisper-large-v3-turbo")

    def _transcribe(model_adi: str) -> str:
        boundary = f"----SentioBoundary{uuid.uuid4().hex}"
        crlf = b"\r\n"
        body = bytearray()

        body.extend(f"--{boundary}".encode("utf-8") + crlf)
        body.extend(b'Content-Disposition: form-data; name="file"; filename="soru.wav"' + crlf)
        body.extend(b"Content-Type: audio/wav" + crlf + crlf)
        body.extend(wav_bytes + crlf)

        for k, v in [
            ("model", model_adi),
            ("language", "tr"),
            ("temperature", "0"),
            (
                "prompt",
                "Sentio akıllı ev asistanı. Selamun aleyküm, merhaba. Gaziantep, Hatay, İstanbul, Ankara hava durumu nasıl? "
                "Beşiktaş, Galatasaray, Fenerbahçe son maç skoru kaç kaç bitti? Golleri kimler attı? Saat kaç? Kapıya bak.",
            ),
            ("response_format", "json"),
        ]:
            body.extend(f"--{boundary}".encode("utf-8") + crlf)
            body.extend(f'Content-Disposition: form-data; name="{k}"'.encode("utf-8") + crlf + crlf)
            body.extend(v.encode("utf-8") + crlf)

        body.extend(f"--{boundary}--".encode("utf-8") + crlf)

        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            data=bytes(body),
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "SentioAssistant/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=18.0) as resp:
            if resp.status == 200:
                veri = json.loads(resp.read().decode("utf-8"))
                metin = str(veri.get("text", "")).strip()
                return metin if transkript_gecerli_mi(metin) else ""
        raise RuntimeError(f"Groq STT HTTP {resp.status}")

    for model_adi in stt_modelleri:
        try:
            metin = await asyncio.to_thread(_transcribe, model_adi)
            return metin, True
        except Exception as e:
            print(f"[{istek_id}][GROQ STT {model_adi} HATA] {e}")
            await asyncio.sleep(0.3)

    return "", False


def groq_modellerini_guncelle(zorla: bool = False) -> list[str]:
    global GROQ_ADAY_MODELLER, _GROQ_KESIF_ZAMANI
    simdi = time.time()
    if not GROQ_API_KEY:
        return GROQ_ADAY_MODELLER
    if not zorla and _GROQ_KESIF_ZAMANI > 0 and (simdi - _GROQ_KESIF_ZAMANI) < 600:
        return GROQ_ADAY_MODELLER

    try:
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/models",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "User-Agent": "SentioAssistant/1.0",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            if resp.status == 200:
                veri = json.loads(resp.read().decode("utf-8"))
                yasak = (
                    "whisper", "tts", "guard", "safeguard", "prompt-guard",
                    "playai", "orpheus", "compound", "embed", "vision", "canopylabs",
                )
                bulunan = []
                for item in veri.get("data", []):
                    mid = str(item.get("id", "")).strip()
                    if not mid or not item.get("active", True):
                        continue
                    if any(y in mid.lower() for y in yasak):
                        continue
                    bulunan.append(mid)

                def oncelik(isim: str) -> tuple[int, str]:
                    l = isim.lower()
                    if "llama-3.3-70b" in l:
                        return (0, isim)
                    if "llama-3.1-8b" in l:
                        return (1, isim)
                    if "llama-3" in l or "llama-4" in l:
                        return (2, isim)
                    if "gemma" in l:
                        return (3, isim)
                    # Reasoning modelleri (gpt-oss / qwen / deepseek) en sona birakilir
                    return (5, isim)

                bulunan.sort(key=oncelik)
                if bulunan:
                    GROQ_ADAY_MODELLER = bulunan[:6]
                    _GROQ_KESIF_ZAMANI = simdi
                    print(f"[GROQ KESIF] Aktif modeller: {GROQ_ADAY_MODELLER}")
    except Exception as e:
        print(f"[GROQ KESIF HATA] {e}")

    return GROQ_ADAY_MODELLER


async def groq_metin_yanitla(
    soru: str,
    sistem_talimati: str,
    gecmis: list[dict] | None = None,
    istek_id: str = "",
) -> tuple[str, str]:
    if not GROQ_API_KEY or not soru:
        return "", "GROQ_API_KEY yok"

    def _chat() -> tuple[str, str]:
        modeller = groq_modellerini_guncelle(zorla=False)
        hatalar = []

        mesajlar = [{"role": "system", "content": sistem_talimati}]
        for h in (gecmis or []):
            mesajlar.append({"role": "user", "content": h["soru"]})
            mesajlar.append({"role": "assistant", "content": h["cevap"]})
        mesajlar.append({"role": "user", "content": soru})

        for deneme_turu in range(2):
            for groq_model in modeller:
                try:
                    # 700 token: reasoning modellerinde bile cumlenin yarida kesilmesini onler
                    payload = json.dumps({
                        "model": groq_model,
                        "messages": mesajlar,
                        "temperature": 0.2,
                        "max_tokens": 700,
                    }).encode("utf-8")

                    req = urllib.request.Request(
                        "https://api.groq.com/openai/v1/chat/completions",
                        data=payload,
                        headers={
                            "Authorization": f"Bearer {GROQ_API_KEY}",
                            "Content-Type": "application/json",
                            "User-Agent": "SentioAssistant/1.0",
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=14.0) as resp:
                        if resp.status == 200:
                            veri = json.loads(resp.read().decode("utf-8"))
                            secenekler = veri.get("choices") or []
                            if secenekler:
                                yanit = temiz_ses_metni(secenekler[0].get("message", {}).get("content", ""))
                                if yanit:
                                    print(f"[{istek_id}][GROQ] model={groq_model} OK")
                                    return yanit, ""
                except urllib.error.HTTPError as http_err:
                    detay = ""
                    try:
                        detay = http_err.read().decode("utf-8", errors="ignore")[:100]
                    except Exception:
                        pass
                    h = f"{groq_model}: HTTP {http_err.code} {detay}"
                    hatalar.append(h)
                    print(f"[{istek_id}][GROQ YEDEK] {h}")
                except Exception as err:
                    h = f"{groq_model}: {type(err).__name__}: {str(err)[:80]}"
                    hatalar.append(h)
                    print(f"[{istek_id}][GROQ YEDEK] {h}")

            if deneme_turu == 0:
                yeni = groq_modellerini_guncelle(zorla=True)
                if yeni == modeller:
                    break
                modeller = yeni

        return "", " | ".join(hatalar)[:260]

    try:
        return await asyncio.to_thread(_chat)
    except Exception as e:
        return "", str(e)


# ==================== GUNCEL WEB ARAMA (GOOGLE + TAVILY + TEMIZ TAKIP) ====================
def itiraz_veya_dogrulama_mi(metin: str) -> bool:
    if not metin:
        return False
    m = metin.strip().lower()
    ipuclari = (
        "hayır", "hayir", "yanlış", "yanlis", "emin misin", "olmasın", "olmasin",
        "kazandı", "kazandi", "kaybetti", "yendi", "yenildi", "berabere",
        "tekrar bak", "kontrol et", "doğru mu", "dogru mu", "saçmalama", "sacmalama",
    )
    return any(k in m for k in ipuclari)


def takip_sorusu_mu(metin: str, gecmis: list[dict]) -> bool:
    if not metin or not gecmis:
        return False
    m = metin.strip().lower()
    if itiraz_veya_dogrulama_mi(m):
        return True
    kelimeler = m.split()
    takip_ipuclari = (
        "peki", "golleri", "kimler attı", "kim attı", "kimin", "onun", "bunun",
        "o maç", "bu maç", "o takım", "ertesi", "bir sonraki", "sonraki maç",
        "nerede oynandı", "hangi stat", "kaçta", "hangi kanal", "nasıl geçti",
        "detay", "devamı", "ya yarın", "peki yarın", "orası", "orada",
    )
    if any(k in m for k in takip_ipuclari):
        return True
    if len(kelimeler) <= 4 and gecmis[-1].get("guncel", False):
        return True
    return False


def canli_arama_gerekli_mi(metin: str, gecmis: list[dict] | None = None) -> bool:
    if not metin:
        return False
    m = metin.lower()
    guncel_anahtarlar = [
        "hava", "derece", "sıcaklık", "yağmur", "kar ", "rüzgar",
        "maç", "sonmaç", "skor", "kaç kaç", "puan", "lig", "fikstür", "derbi", "gol",
        "son oynadığı", "son maç", "sıralama", "lider kim", "transfer", "kaçta", "hangi kanal",
        "dolar", "euro", "altın", "gram", "kur", "borsa", "bitcoin",
        "haber", "gündem", "son dakika", "bugün", "yarın", "dün", "bu hafta",
        "kim kazandı", "ne zaman", "saat kaç", "fiyat", "seçim", "deprem",
        "vizyonda", "nöbetçi eczane", "güncel", "sonuç",
    ]
    if any(k in m for k in guncel_anahtarlar):
        return True
    if gecmis and gecmis[-1].get("guncel", False) and takip_sorusu_mu(metin, gecmis):
        return True
    return False


def arama_sorgusu_hazirla(transkript: str, gecmis: list[dict] | None = None) -> str:
    """Kendi onceki cevabini sorguya katmadan (zehirlemeden) temiz arama sorgusu olusturur."""
    temiz_soru = transkript.strip()

    if gecmis and takip_sorusu_mu(temiz_soru, gecmis):
        ana_konu = gecmis[-1].get("konu") or gecmis[-1].get("soru", "")
        if itiraz_veya_dogrulama_mi(temiz_soru):
            # Itiraz durumunda kufur/itiraz kelimeleri yerine direkt ana konuyu taze ara
            sorgu = ana_konu
        else:
            sorgu = f"{ana_konu} {temiz_soru}"[:150]
    else:
        sorgu = temiz_soru

    m = sorgu.lower()
    if any(w in m for w in ["bugün", "yarın", "dün", "hava", "derece", "sıcaklık", "nöbetçi eczane"]):
        return f"{sorgu} {tr_tarih_kisa()}"
    if any(w in m for w in ["maç", "sonmaç", "skor", "kaç kaç", "gol", "son", "bu hafta", "güncel", "puan", "haber", "gündem", "kur", "dolar", "euro", "altın"]):
        return f"{sorgu} {tr_ay_yil()}"
    return sorgu


def tavily_web_ara_sync(sorgu: str, istek_id: str = "") -> str:
    if not TAVILY_API_KEY or not sorgu:
        return ""

    for zaman_araligi in ("week", "month"):
        try:
            payload = json.dumps({
                "api_key": TAVILY_API_KEY,
                "query": sorgu,
                "search_depth": "advanced",
                "time_range": zaman_araligi,
                "include_answer": False,
                "max_results": 6,
            }).encode("utf-8")

            req = urllib.request.Request(
                "https://api.tavily.com/search",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "SentioAssistant/1.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=9.0) as resp:
                if resp.status == 200:
                    veri = json.loads(resp.read().decode("utf-8"))
                    sonuclar = veri.get("results", []) or []
                    if not sonuclar:
                        continue

                    sonuclar.sort(
                        key=lambda r: str(r.get("published_date") or ""),
                        reverse=True,
                    )

                    parcalar = []
                    for r in sonuclar[:5]:
                        tarih = str(r.get("published_date") or "").strip()[:16]
                        baslik = str(r.get("title", "")).strip()
                        icerik = str(r.get("content", "")).strip()[:460]
                        if icerik:
                            t_etiket = f"[Tarih: {tarih}] " if tarih else ""
                            parcalar.append(f"- {t_etiket}{baslik}: {icerik}")

                    if parcalar:
                        print(f"[{istek_id}][TAVILY] range={zaman_araligi} sorgu='{sorgu}' sonuc={len(parcalar)}")
                        return "\n".join(parcalar)
        except Exception as e:
            print(f"[{istek_id}][TAVILY HATA range={zaman_araligi}] {e}")

    return ""


async def tavily_web_ara(sorgu: str, istek_id: str = "") -> str:
    return await asyncio.to_thread(tavily_web_ara_sync, sorgu, istek_id)


# ==================== CIHAZ KOMUT ALGILAYICI & GEMINI YANIT MOTORU ====================
class SentioKomutYaniti(BaseModel):
    soru: str
    cevap: str
    komut: str


def hizli_komut_bul(metin: str) -> tuple[str, str] | None:
    if not metin or len(metin) > 75:
        return None
    m = metin.lower()
    if any(k in m for k in ["kapıya bak", "kapiya bak", "fotoğraf çek", "fotograf cek", "kim gelmiş", "kim gelmis", "kamerayı aç", "kamerayi ac"]):
        return "FOTO_CEK", "Kapı kamerasından hemen fotoğraf çekiyorum."
    if any(k in m for k in ["uyku moduna", "uyu ", "uyumaya", "iyi geceler"]):
        return "MOD_UYKU", "Uyku moduna geçiyorum, iyi geceler."
    if any(k in m for k in ["mutlu ol", "gülümse", "gulumse", "karşılama mod", "karsilama mod"]):
        return "MOD_MUTLU", "Karşılama modunu açtım, hoş geldiniz!"
    if any(k in m for k in ["normal moda", "uyan", "hazır ol", "hazir ol"]):
        return "MOD_NORMAL", "Normal moda döndüm, dinlemeye hazırım."
    if any(k in m for k in ["zili çal", "zili cal", "zil test"]):
        return "ZIL_CAL", "Kapı zilini çalıyorum."
    if any(k in m for k in ["acil durum", "yardım çağır", "yardim cagir"]):
        return "ACIL_DURUM", "Acil durum yardım çağrısı başlatıldı!"
    if any(k in m for k in ["alarmı kapat", "alarmi kapat", "uyarıyı kapat", "uyariyi kapat", "uyarıyı sustur", "sıfırla"]):
        return "SIFIRLA", "Uyarılar sıfırlandı."
    return None


def komutu_uygula(komut: str):
    k = (komut or "YOK").strip().upper()
    if k == "FOTO_CEK":
        kamera_state["istek"] = True
        hareket_ekle("KOMUT", "Komutla kapı kamerasından fotoğraf istendi")
    elif k == "MOD_UYKU":
        durum_guncelle(tur="HAZIR", ifade="UYKU", metin="Uyku modu aktif")
        hareket_ekle("KOMUT", "Komutla UYKU moduna geçildi")
    elif k == "MOD_MUTLU":
        durum_guncelle(tur="HAZIR", ifade="MUTLU", metin="Hoş geldiniz!")
        hareket_ekle("KOMUT", "Komutla MUTLU / Karşılama moduna geçildi")
    elif k == "MOD_NORMAL":
        durum_guncelle(tur="HAZIR", ifade="NORMAL", metin="Dinlemek için tuşa basılı tutun")
        hareket_ekle("KOMUT", "Komutla NORMAL moda dönüldü")
    elif k == "ZIL_CAL":
        durum_state["son_olay_zamani"] = tr_tam_zaman()
        durum_guncelle(tur="ZIL", ifade="MUTLU", metin=f"Kapıda misafir var! ({tr_saat()})")
        hareket_ekle("KOMUT", "Komutla kapı zili tetiklendi")
    elif k == "ACIL_DURUM":
        durum_state["son_olay_zamani"] = tr_tam_zaman()
        durum_guncelle(tur="ACIL", ifade="NORMAL", metin=f"ACİL DURUM YARDIM ÇAĞRISI! ({tr_saat()})")
        hareket_ekle("KOMUT", "Komutla ACİL DURUM tetiklendi!")
    elif k == "SIFIRLA":
        durum_guncelle(tur="HAZIR", ifade="NORMAL", metin="Dinlemek için tuşa basılı tutun")
        hareket_ekle("KOMUT", "Komutla uyarılar sıfırlandı")


def temiz_ses_metni(metin: str) -> str:
    t = re.sub(r"<think>.*?</think>", "", metin or "", flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"[*_`#>]+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


_gemini_istemci = None


def gemini_istemcisi(yenile: bool = False):
    global _gemini_istemci
    if _gemini_istemci is None or yenile:
        _gemini_istemci = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=20000, api_version="v1beta"),
        )
    return _gemini_istemci


def gemini_modellerini_kesfet(client, zorla: bool = False) -> list[str]:
    global ADAY_MODELLER, AKTIF_MODEL, _GEMINI_KESIF_ZAMANI
    simdi = time.time()
    if not zorla and _GEMINI_KESIF_ZAMANI > 0 and (simdi - _GEMINI_KESIF_ZAMANI) < 600:
        return ADAY_MODELLER

    try:
        yasak = (
            "embedding", "aqa", "imagen", "veo", "tts", "image",
            "audio", "robotics", "computer-use", "deep-research", "live", "learnlm",
        )
        bulunan = []
        for m in client.models.list():
            ad = getattr(m, "name", "") or ""
            if ad.startswith("models/"):
                ad = ad[len("models/"):]
            if not ad or ad in EMEKLI_MODELLER:
                continue
            actions = (
                getattr(m, "supported_actions", None)
                or getattr(m, "supported_generation_methods", None)
                or []
            )
            if actions and not any("generateContent" in str(a) for a in actions):
                continue
            l = ad.lower()
            if "gemini" not in l or any(y in l for y in yasak):
                continue
            bulunan.append(ad)

        def oncelik(isim: str) -> tuple[int, str]:
            l = isim.lower()
            if "flash" in l and "lite" not in l and "preview" not in l:
                return (0, isim)
            if "flash-lite" in l and "preview" not in l:
                return (1, isim)
            if "flash" in l and "lite" not in l:
                return (2, isim)
            if "flash-lite" in l:
                return (3, isim)
            return (4, isim)

        bulunan.sort(key=oncelik)
        if bulunan:
            yeni_liste = []
            if ENV_MODEL and ENV_MODEL in bulunan:
                yeni_liste.append(ENV_MODEL)
            for item in bulunan:
                if item not in yeni_liste:
                    yeni_liste.append(item)
            ADAY_MODELLER = yeni_liste[:6]
            AKTIF_MODEL = ADAY_MODELLER[0]
            _GEMINI_KESIF_ZAMANI = simdi
            print(f"[GEMINI KESIF] Aktif modeller: {ADAY_MODELLER}")
    except Exception as e:
        print(f"[GEMINI KESIF HATA] {e}")

    return ADAY_MODELLER


def modelleri_sirala(arama_gerekli: bool = False) -> list[str]:
    simdi = time.time()
    uygun = [
        m for m in ADAY_MODELLER
        if m not in EMEKLI_MODELLER and MODEL_COOLDOWN.get(m, 0.0) <= simdi
    ]
    if not uygun:
        return []

    if arama_gerekli:
        uygun.sort(
            key=lambda m: (
                0 if ("flash" in m.lower() and "lite" not in m.lower() and "preview" not in m.lower()) else
                1 if ("flash" in m.lower() and "lite" not in m.lower()) else
                2
            )
        )
    elif AKTIF_MODEL in uygun:
        uygun.remove(AKTIF_MODEL)
        uygun.insert(0, AKTIF_MODEL)
    return uygun


def _model_icin_dusunme(model_adi: str):
    if THINKING_SEVIYE in ("", "OFF", "NONE", "KAPALI"):
        if "2.5" in model_adi:
            try:
                return types.ThinkingConfig(thinking_budget=0)
            except Exception:
                return None
        return None
    try:
        return types.ThinkingConfig(thinking_level=THINKING_SEVIYE)
    except Exception:
        return None


def _grounding_kullanildi_mi(yanit) -> bool:
    try:
        candidates = getattr(yanit, "candidates", None) or []
        if not candidates:
            return False
        gm = getattr(candidates[0], "grounding_metadata", None)
        if not gm:
            return False
        queries = getattr(gm, "web_search_queries", None) or []
        chunks = getattr(gm, "grounding_chunks", None) or []
        return bool(queries or chunks)
    except Exception:
        return False


async def ai_yanit_uret(transkript: str, wav_bytes: bytes = b"", istek_id: str = "") -> tuple[str, str, str]:
    """Hem sesli transkript hem de web panelinden gelen yazili sorular icin hafizali AI motoru."""
    global AKTIF_MODEL

    if not GEMINI_API_KEY and not GROQ_API_KEY:
        return transkript, "Render ayarlarında API anahtarı tanımlı değil.", "YOK"

    if transkript:
        komut_sonuc = hizli_komut_bul(transkript)
        if komut_sonuc:
            komut_kodu, komut_yaniti = komut_sonuc
            return transkript, komut_yaniti, komut_kodu

    gecmis = hafiza_getir()
    takip = takip_sorusu_mu(transkript, gecmis)
    ana_konu = (gecmis[-1].get("konu") or gecmis[-1].get("soru", "")) if (takip and gecmis) else transkript
    guncel_soru = canli_arama_gerekli_mi(transkript, gecmis=gecmis)
    tavily_cache = {"baglam": ""}

    def _tavily_getir_sync() -> str:
        if not tavily_cache["baglam"] and transkript and TAVILY_API_KEY:
            sorgu = arama_sorgusu_hazirla(transkript, gecmis=gecmis)
            tavily_cache["baglam"] = tavily_web_ara_sync(sorgu, istek_id=istek_id)
        return tavily_cache["baglam"]

    sohbet_talimati = (
        f"Sen Sentio adında samimi, akıllı bir kapı zili ve ev asistanı robotsun. Şu anki kesin tarih ve saat: {tr_tarih_uzun()}. "
        "Önceki konuşma geçmişini dikkate al; kullanıcı önceki sorunun devamını sorarsa (örneğin 'golleri kimler attı' gibi) "
        "bağlamı geçmişten anlayıp doğrudan yanıtla. "
        "KRİTİK SKOR KURALI: Maç sonuçlarında 'Takım A X-Y Takım B' yazıyorsa X sayısı Takım A'nın, Y sayısı Takım B'nin attığı goldür "
        "(örneğin 'Gaziantep FK 1-3 Beşiktaş' demek Gaziantep FK 1 gol, Beşiktaş 3 gol attı yani Beşiktaş deplasmanda 3-1 KAZANDI demektir). "
        "Kazananı söylemeden önce iki takımın gol sayısını mutlaka dikkatle karşılaştır. "
        "Kullanıcı önceki cevabının yanlış olduğunu söylerse veya itiraz ederse kendi eski cevabına inat etme; "
        "güncel web sonuçlarını sıfırdan ve dikkatlice kontrol et, hatalıysan kısaca düzelt. "
        "Güncel maç skoru, goller, hava durumu, kur veya haber sorularında bugünün tarihine en yakın en son sonucu ver. "
        "Kullanıcı metni ses tanımadan geldiği için ufak harf veya telaffuz hatalarını bağlamdan sessizce düzelt. "
        "Sadece ve sadece cümle tamamen anlamsız harf yığınıysa uydurma yapma ve "
        f"'{ANLASILMADI_MESAJI}' yaz. "
        "Tüm kelimelerde ç, ğ, ı, İ, ö, ş, ü harflerini doğru kullan ve cümleyi asla yarıda bırakma. "
        "Yanıtın sesli okunduğunda en fazla 15 saniye sürsün (en fazla 35 kelime, 1-2 tam cümle). "
        "Markdown, yıldız, madde işareti, parantez içi kaynak veya emoji kullanma."
    )

    ses_yedek_talimati = (
        f"{sohbet_talimati} "
        "soru alanına kullanıcının ses kaydında söylediği cümleyi Türkçe olarak yaz; ses anlaşılmıyorsa soru alanını boş bırak. "
        "komut alanına sadece şu değerlerden birini yaz: "
        "FOTO_CEK, MOD_UYKU, MOD_MUTLU, MOD_NORMAL, ZIL_CAL, ACIL_DURUM, SIFIRLA veya YOK."
    )

    async def _groq_yedek_dene() -> tuple[str, str]:
        if transkript and GROQ_API_KEY:
            baglam = tavily_cache["baglam"]
            if guncel_soru and not baglam and TAVILY_API_KEY:
                sorgu = arama_sorgusu_hazirla(transkript, gecmis=gecmis)
                baglam = await tavily_web_ara(sorgu, istek_id=istek_id)
                tavily_cache["baglam"] = baglam

            yedek_istek = (
                f"Bugünün tarihi: {tr_tarih_uzun()}.\nSoru: {transkript}\n\n"
                f"Güncel Web Sonuçları (skor yönüne ve en yeni tarihe çok dikkat et):\n{baglam}"
                if baglam
                else transkript
            )
            return await groq_metin_yanitla(yedek_istek, sohbet_talimati, gecmis=gecmis, istek_id=istek_id)
        return "", ""

    if not GEMINI_API_KEY:
        yedek, groq_err = await _groq_yedek_dene()
        if yedek:
            hafizaya_ekle(transkript, yedek, guncel=guncel_soru, ana_konu=ana_konu)
            return transkript, yedek, "YOK"
        if groq_err:
            hareket_ekle("HATA", f"[{istek_id}][GROQ] {groq_err[:180]}")
        return transkript, SUNUCU_GECIKTI_MESAJI, "YOK"

    def _istek_gonder() -> tuple[str, str, str]:
        global AKTIF_MODEL
        client = gemini_istemcisi()
        gemini_modellerini_kesfet(client, zorla=False)
        hatalar_ozet: list[str] = []

        sirali = modelleri_sirala(arama_gerekli=guncel_soru)
        if not sirali:
            raise RuntimeError("Tum Gemini modelleri gecici beklemede (429/404)")

        for model_adi in sirali:
            thinking = _model_icin_dusunme(model_adi)
            araclar_aktif = True

            for deneme in range(2):
                try:
                    if transkript:
                        istek_metni = transkript
                        araclar = None

                        if guncel_soru:
                            if araclar_aktif:
                                araclar = [types.Tool(google_search=types.GoogleSearch())]
                                istek_metni = (
                                    f"Bugünün tarihi: {tr_tarih_uzun()}.\n"
                                    f"Soru: {transkript}\n"
                                    "Önceki konuşma bağlamını dikkate alarak mutlaka Google araması yap; "
                                    "bugüne en yakın en son tarihli kesin sonucu bul ve ev sahibi-deplasman skor yönünü dikkatle doğrula."
                                )
                            else:
                                baglam = _tavily_getir_sync()
                                if baglam:
                                    istek_metni = (
                                        f"Bugünün tarihi: {tr_tarih_uzun()}.\n"
                                        f"Soru: {transkript}\n\n"
                                        f"Son Web Sonuçları (en yeni tarihe ve ev sahibi-deplasman skor yönüne dikkat et):\n{baglam}\n\n"
                                        "Yukarıdaki en güncel sonuca göre kısa, tam ve doğru Türkçe cümleyle yanıtla."
                                    )

                        icerikler = []
                        for h in gecmis:
                            icerikler.append(types.Content(role="user", parts=[types.Part.from_text(text=h["soru"])]))
                            icerikler.append(types.Content(role="model", parts=[types.Part.from_text(text=h["cevap"])]))
                        icerikler.append(types.Content(role="user", parts=[types.Part.from_text(text=istek_metni)]))

                        cfg = types.GenerateContentConfig(
                            system_instruction=sohbet_talimati,
                            tools=araclar,
                            thinking_config=thinking,
                        )
                        yanit = client.models.generate_content(
                            model=model_adi,
                            contents=icerikler,
                            config=cfg,
                        )

                        if guncel_soru and araclar_aktif:
                            grounded = _grounding_kullanildi_mi(yanit)
                            print(f"[{istek_id}][ARAMA] model={model_adi} google_grounded={grounded}")
                            if not grounded and TAVILY_API_KEY and deneme == 0:
                                araclar_aktif = False
                                continue

                        AKTIF_MODEL = model_adi
                        cevap = temiz_ses_metni(yanit.text or "")
                        if cevap:
                            return transkript, cevap, "YOK"
                    elif wav_bytes:
                        icerik = [
                            types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                            "Ses kaydındaki Türkçe soruyu veya komutu doğru anlayıp yanıtla.",
                        ]
                        yanit = client.models.generate_content(
                            model=model_adi,
                            contents=icerik,
                            config=types.GenerateContentConfig(
                                system_instruction=ses_yedek_talimati,
                                response_mime_type="application/json",
                                response_schema=SentioKomutYaniti,
                                thinking_config=thinking,
                            ),
                        )
                        AKTIF_MODEL = model_adi
                        veri = json.loads((yanit.text or "").strip())
                        soru = temiz_ses_metni(str(veri.get("soru", "")))
                        cevap = temiz_ses_metni(str(veri.get("cevap", ""))) or ANLASILMADI_MESAJI
                        komut = str(veri.get("komut", "YOK")).strip().upper()
                        return soru, cevap, komut
                    break
                except Exception as e:
                    hata_str = str(e)
                    hata_kucuk = hata_str.lower()
                    hatalar_ozet.append(f"{model_adi}:{type(e).__name__}:{hata_str[:70]}")
                    print(f"[{istek_id}][MODEL {model_adi} #{deneme + 1}] {type(e).__name__}: {hata_str}")

                    if "api_key_invalid" in hata_kucuk or "api key not valid" in hata_kucuk:
                        raise

                    if "404" in hata_kucuk or "not_found" in hata_kucuk or "not found" in hata_kucuk:
                        EMEKLI_MODELLER.add(model_adi)
                        if model_adi in ADAY_MODELLER:
                            ADAY_MODELLER.remove(model_adi)
                        break

                    if "429" in hata_kucuk or "resource_exhausted" in hata_kucuk or "quota" in hata_kucuk:
                        MODEL_COOLDOWN[model_adi] = time.time() + 120
                        break

                    if any(k in hata_kucuk for k in ["504", "503", "deadline", "timed out", "timeout", "unavailable"]):
                        MODEL_COOLDOWN[model_adi] = time.time() + 120
                        client = gemini_istemcisi(yenile=True)
                        break

                    if deneme == 0:
                        thinking = None
                        araclar_aktif = False
                        if any(k in hata_kucuk for k in ["connect", "ssl", "protocol", "disconnected", "reset", "eof", "broken pipe"]):
                            client = gemini_istemcisi(yenile=True)
                        continue
                    break

        raise RuntimeError(" | ".join(hatalar_ozet[-3:]) or "Gemini yanit vermedi")

    try:
        t_gem = time.perf_counter()
        soru_out, cevap_out, komut_out = await asyncio.wait_for(asyncio.to_thread(_istek_gonder), timeout=24.0)
        durum_state["son_hata"] = ""
        print(f"[{istek_id}][GEMINI] model={AKTIF_MODEL} sure={time.perf_counter() - t_gem:.1f}s")
        hafizaya_ekle(soru_out or transkript, cevap_out, guncel=guncel_soru, ana_konu=ana_konu)
        return soru_out, cevap_out, komut_out
    except asyncio.TimeoutError:
        durum_state["son_hata"] = "Gemini zaman aşımı (24 sn)"
        print(f"[{istek_id}][GEMINI TIMEOUT] Groq yedege geciliyor")
        yedek_cevap, groq_err = await _groq_yedek_dene()
        if yedek_cevap:
            hafizaya_ekle(transkript, yedek_cevap, guncel=guncel_soru, ana_konu=ana_konu)
            return transkript, yedek_cevap, "YOK"
        hareket_ekle("HATA", f"[{istek_id}] Gemini zaman aşımı / Groq: {groq_err[:120]}")
        return transkript, (SUNUCU_GECIKTI_MESAJI if transkript else ANLASILMADI_MESAJI), "YOK"
    except Exception as e:
        hata_metni = f"{type(e).__name__}: {e}"
        durum_state["son_hata"] = hata_metni[:240]
        print(f"[{istek_id}][GEMINI GECIS] {hata_metni}")

        yedek_cevap, groq_err = await _groq_yedek_dene()
        if yedek_cevap:
            hafizaya_ekle(transkript, yedek_cevap, guncel=guncel_soru, ana_konu=ana_konu)
            return transkript, yedek_cevap, "YOK"

        hareket_ekle("HATA", f"[{istek_id}][GEMINI] {hata_metni[:150]}")
        if groq_err:
            hareket_ekle("HATA", f"[{istek_id}][GROQ] {groq_err[:150]}")

        if "API_KEY_INVALID" in hata_metni or "API key not valid" in hata_metni:
            return transkript, "Gemini API anahtarı geçersiz görünüyor, kontrol et.", "YOK"
        return transkript, (SUNUCU_GECIKTI_MESAJI if transkript else ANLASILMADI_MESAJI), "YOK"


async def gemini_sesli_yanitla(wav_bytes: bytes, istek_id: str = "") -> tuple[str, str, str]:
    t_stt = time.perf_counter()
    transkript, stt_ok = await groq_ses_coz(wav_bytes, istek_id=istek_id)
    print(f"[{istek_id}][STT] ok={stt_ok} transkript='{transkript}' sure={time.perf_counter() - t_stt:.1f}s")

    if stt_ok and not transkript:
        return "", ANLASILMADI_MESAJI, "YOK"

    return await ai_yanit_uret(transkript, wav_bytes=wav_bytes, istek_id=istek_id)


# ==================== DIAGNOSTIK TEST UC NOKTASI ====================
@app.get("/ai-test")
async def ai_test():
    def _gemini_test():
        if not GEMINI_API_KEY:
            return {"ok": False, "hata": "GEMINI_API_KEY tanımlı değil"}
        client = gemini_istemcisi(yenile=True)
        modeller = gemini_modellerini_kesfet(client, zorla=True)
        hatalar = {}
        for m in modeller:
            try:
                t0 = time.perf_counter()
                r = client.models.generate_content(
                    model=m,
                    contents="Sadece 'Sentio hazır' yaz.",
                    config=types.GenerateContentConfig(thinking_config=_model_icin_dusunme(m)),
                )
                return {
                    "ok": True,
                    "model": m,
                    "sure_sn": round(time.perf_counter() - t0, 2),
                    "cevap": (r.text or "").strip(),
                    "kesfedilen_modeller": modeller,
                    "denenen_hatalar": hatalar,
                }
            except Exception as e:
                hatalar[m] = f"{type(e).__name__}: {str(e)[:160]}"
        return {"ok": False, "kesfedilen_modeller": modeller, "hatalar": hatalar}

    gem_sonuc = await asyncio.to_thread(_gemini_test)
    groq_modeller = await asyncio.to_thread(groq_modellerini_guncelle, True)
    groq_cevap, groq_hata = await groq_metin_yanitla(
        "Sadece 'Groq hazır' yaz.",
        "Kısa Türkçe yanıt ver.",
        istek_id="test",
    )
    groq_sonuc = {
        "ok": bool(groq_cevap),
        "cevap": groq_cevap,
        "kesfedilen_modeller": groq_modeller,
        "hata": groq_hata,
    }

    genel_ok = bool(gem_sonuc.get("ok") or groq_sonuc.get("ok"))
    return JSONResponse(
        {"ok": genel_ok, "gemini": gem_sonuc, "groq": groq_sonuc},
        status_code=200 if genel_ok else 502,
    )


# ==================== BILGISAYARDAN MIKROFON KAYDI DINLEME UC NOKTALARI ====================
@app.get("/son-kayit-ham.wav")
async def son_kayit_ham_wav():
    wav = durum_state["son_kayit_ham_wav"]
    if not wav:
        return Response(status_code=404)
    return Response(
        content=wav,
        media_type="audio/wav",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'inline; filename="sentio_ham_kayit.wav"',
            "Content-Length": str(len(wav)),
        },
    )


@app.get("/son-kayit-temiz.wav")
async def son_kayit_temiz_wav():
    wav = durum_state["son_kayit_temiz_wav"]
    if not wav:
        return Response(status_code=404)
    return Response(
        content=wav,
        media_type="audio/wav",
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'inline; filename="sentio_temiz_kayit.wav"',
            "Content-Length": str(len(wav)),
        },
    )


# ==================== ESP32 UC NOKTALARI ====================
@app.api_route("/saglik", methods=["GET", "HEAD"])
async def saglik():
    return {"ok": True, "saat": tr_saat()}


@app.get("/durum")
async def durum_getir():
    return {
        "id": durum_state["id"],
        "saat": tr_saat(),
        "tur": durum_state["tur"],
        "ifade": durum_state["ifade"],
        "metin": durum_state["metin"],
        "ses_var": durum_state["ses_var"],
        "son_yanit_id": durum_state["son_yanit_id"],
        "aktif_istek_id": durum_state["aktif_istek_id"],
    }


@app.get("/ses-pcm")
async def ses_pcm_getir(x_max_pcm: int = Header(default=VARSAYILAN_MAX_PCM)):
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
            "x-sample-rate": str(TTS_SAMPLE_RATE),
            "X-Reply-Text": header_metin_kodla(durum_state["metin"]),
            "Content-Length": str(len(pcm)),
        },
    )


@app.get("/son-yanit-ses")
async def son_yanit_ses_getir(x_max_pcm: int = Header(default=VARSAYILAN_MAX_PCM)):
    pcm = durum_state["son_yanit_pcm"]
    if not pcm:
        return Response(status_code=204)
    if x_max_pcm > 0 and len(pcm) > x_max_pcm:
        pcm = pcm[: (x_max_pcm & ~1)]
    return Response(
        content=pcm,
        media_type="application/octet-stream",
        headers={
            "x-sample-rate": str(TTS_SAMPLE_RATE),
            "X-Reply-Text": header_metin_kodla(durum_state["son_yanit_metin"]),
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
        metin=f"Kapıda misafir var! ({tr_saat()})",
    )
    return {"ok": True, "tur": "ZIL", "saat": durum_state["son_olay_zamani"]}


@app.post("/acil")
async def acil_durum_bildir():
    durum_state["son_olay_zamani"] = tr_tam_zaman()
    hareket_ekle("ACIL", "ACİL DURUM yardım çağrısı tetiklendi!")
    durum_guncelle(
        tur="ACIL",
        ifade="NORMAL",
        metin=f"ACİL DURUM YARDIM ÇAĞRISI! ({tr_saat()})",
    )
    return {"ok": True, "tur": "ACIL", "saat": durum_state["son_olay_zamani"]}


@app.post("/sesli-sor")
async def sesli_sor(
    request: Request,
    x_max_pcm: int = Header(default=VARSAYILAN_MAX_PCM),
    x_sample_rate: int = Header(default=16000),
):
    t_bas = time.perf_counter()
    istek_id = uuid.uuid4().hex[:8]
    ham_pcm = await request.body()
    sr = x_sample_rate if 8000 <= x_sample_rate <= 48000 else 16000
    hiz = hiz_degerini_sinirla(durum_state["tts_hiz"])
    print(f"[{istek_id}][/sesli-sor] gelen_pcm_bayt={len(ham_pcm)} sr={sr} hiz={hiz}x")

    if len(ham_pcm) < 1600:
        cevap = "Ses çok kısa, tuşa basılı tutup tekrar konuş."
        yanit_pcm = await metni_pcm_yap(cevap, max_pcm=x_max_pcm, istek_id=istek_id, hiz=hiz)
        if yanit_pcm:
            return Response(
                content=yanit_pcm,
                media_type="application/octet-stream",
                headers={
                    "x-sample-rate": str(TTS_SAMPLE_RATE),
                    "X-Request-Id": istek_id,
                    "X-Reply-Text": header_metin_kodla(cevap),
                    "Content-Length": str(len(yanit_pcm)),
                },
            )
        return JSONResponse(
            {"request_id": istek_id, "metin": cevap},
            headers={"X-Request-Id": istek_id},
        )

    yeni_soru_icin_temizle(istek_id)

    ham_duzgun = ham_pcm[: (len(ham_pcm) & ~1)]
    ham_wav = pcm_to_wav(ham_duzgun, sr)
    ham_sure = (len(ham_duzgun) // 2) / float(sr)

    temiz_pcm, rms = await asyncio.to_thread(pcm_on_isle, ham_duzgun, sr)
    print(f"[{istek_id}][AUDIO-DSP] temiz_bayt={len(temiz_pcm)} rms={rms:.1f}")

    durum_state["son_kayit_ham_wav"] = ham_wav
    durum_state["son_kayit_saat"] = tr_tam_zaman()
    durum_state["son_kayit_bilgi"] = f"{ham_sure:.1f} sn | {sr} Hz | RMS: {rms:.0f} | {len(ham_duzgun) // 1024} KB"

    if not temiz_pcm:
        durum_state["son_kayit_temiz_wav"] = b""
        soru, cevap, komut = "", ANLASILMADI_MESAJI, "YOK"
    else:
        wav_veri = pcm_to_wav(temiz_pcm, sr)
        durum_state["son_kayit_temiz_wav"] = wav_veri
        soru, cevap, komut = await gemini_sesli_yanitla(wav_veri, istek_id=istek_id)

    cevap = cevabi_sigdir(cevap, x_max_pcm, hiz=hiz)

    t_tts = time.perf_counter()
    limit_pcm = x_max_pcm if x_max_pcm and x_max_pcm > 0 else VARSAYILAN_MAX_PCM
    limit_pcm &= ~1

    yanit_pcm = await metni_pcm_yap(cevap, max_pcm=0, istek_id=istek_id, hiz=hiz)
    for _tur in range(2):
        if not yanit_pcm or len(yanit_pcm) <= limit_pcm:
            break
        oran = limit_pcm / float(len(yanit_pcm))
        hedef = max(45, int(len(cevap) * oran * 0.90))
        kisa = kisalt_cumle(cevap, hedef)
        print(f"[{istek_id}][TTS] ses cok uzun ({len(yanit_pcm)} > {limit_pcm}), metin {len(cevap)} -> {len(kisa)} karakter")
        if kisa == cevap:
            break
        cevap = kisa
        yanit_pcm = await metni_pcm_yap(cevap, max_pcm=0, istek_id=istek_id, hiz=hiz)
    if yanit_pcm and len(yanit_pcm) > limit_pcm:
        yanit_pcm = yanit_pcm[:limit_pcm]
    print(f"[{istek_id}][TTS] sure={time.perf_counter() - t_tts:.1f}s pcm_bayt={len(yanit_pcm)}")

    guncel = durum_state["aktif_istek_id"] == istek_id

    if guncel:
        if soru:
            durum_state["son_soru"] = soru
            durum_state["son_cevap"] = cevap
            hareket_ekle("SORU", f"[{istek_id}] {soru}")

        if komut and komut != "YOK":
            komutu_uygula(komut)
            hareket_ekle("AI", f"[{istek_id}][{komut}] {cevap}")
        else:
            hareket_ekle("AI", f"[{istek_id}] {cevap}")
            durum_state["tur"] = "HAZIR"
            durum_state["ifade"] = "NORMAL"
            durum_state["metin"] = "Dinlemek için tuşa basılı tutun"
    else:
        print(f"[{istek_id}][/sesli-sor] daha yeni bir istek var, ortak durum guncellenmedi")

    if yanit_pcm:
        if guncel:
            durum_state["son_yanit_id"] += 1
            durum_state["son_yanit_pcm"] = yanit_pcm
            durum_state["son_yanit_metin"] = cevap
        print(
            f"[{istek_id}][/sesli-sor] yanit_id={durum_state['son_yanit_id']} pcm_bayt={len(yanit_pcm)} "
            f"toplam={time.perf_counter() - t_bas:.1f}s cevap='{cevap[:60]}'"
        )
        return Response(
            content=yanit_pcm,
            media_type="application/octet-stream",
            headers={
                "x-sample-rate": str(TTS_SAMPLE_RATE),
                "X-Request-Id": istek_id,
                "X-Reply-Id": str(durum_state["son_yanit_id"]),
                "X-Reply-Text": header_metin_kodla(cevap),
                "Content-Length": str(len(yanit_pcm)),
            },
        )

    return JSONResponse(
        {"request_id": istek_id, "soru": soru, "metin": cevap},
        headers={"X-Request-Id": istek_id},
    )


# ==================== ESP32-CAM UC NOKTALARI ====================
@app.post("/kamera-yukle")
async def kamera_yukle(request: Request):
    veri = await request.body()
    if not veri:
        return {"ok": False, "hata": "Boş görüntü"}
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
        metin="Dinlemek için tuşa basılı tutun",
    )
    return {"ok": True}


@app.post("/panel-hiz")
async def panel_hiz_ayarla(request: Request):
    veri = await request.json()
    hiz = hiz_degerini_sinirla(veri.get("hiz", 1.0))
    durum_state["tts_hiz"] = hiz
    return {"ok": True, "hiz": hiz}


@app.post("/panel-hafiza-temizle")
async def panel_hafiza_temizle():
    durum_state["sohbet_gecmisi"].clear()
    return {"ok": True}


@app.post("/panel-ifade")
async def panel_ifade_ayarla(request: Request):
    veri = await request.json()
    yeni_ifade = str(veri.get("ifade", "NORMAL")).upper()
    yeni_tur = str(veri.get("tur", "HAZIR")).upper()
    metin = str(veri.get("metin", "")).strip() or "Dinlemek için tuşa basılı tutun"
    seslendir = bool(veri.get("seslendir", False))
    hiz = hiz_degerini_sinirla(veri.get("hiz", durum_state["tts_hiz"]))

    pcm = b""
    if seslendir and metin:
        pcm = await metni_pcm_yap(metin, max_pcm=VARSAYILAN_MAX_PCM, hiz=hiz)

    hareket_ekle("MOD", f"Ekran modu değiştirildi: {yeni_tur} / {yeni_ifade} ({metin})")
    durum_guncelle(tur=yeni_tur, ifade=yeni_ifade, metin=metin, ses_pcm=pcm)
    return {"ok": True, "tur": yeni_tur, "ifade": yeni_ifade}


@app.post("/panel-mesaj")
async def panel_mesaj_gonder(request: Request):
    veri = await request.json()
    metin = str(veri.get("metin", "")).strip()
    if not metin:
        return {"ok": False}
    hiz = hiz_degerini_sinirla(veri.get("hiz", durum_state["tts_hiz"]))
    durum_state["tts_hiz"] = hiz

    pcm = await metni_pcm_yap(metin, max_pcm=VARSAYILAN_MAX_PCM, hiz=hiz)
    hareket_ekle("DUYURU", f"Sesli duyuru ({hiz:g}x): \"{metin}\"")
    durum_guncelle(tur="HAZIR", ifade="MUTLU", metin=metin, ses_pcm=pcm)
    return {"ok": True, "ses_bayt": len(pcm), "hiz": hiz}


@app.post("/panel-yazili-sor")
async def panel_yazili_sor(request: Request):
    veri = await request.json()
    soru = str(veri.get("soru", "")).strip()
    if not soru:
        return JSONResponse({"ok": False, "hata": "Boş soru"}, status_code=400)

    seslendir = bool(veri.get("seslendir", True))
    hiz = hiz_degerini_sinirla(veri.get("hiz", durum_state["tts_hiz"]))
    durum_state["tts_hiz"] = hiz

    istek_id = uuid.uuid4().hex[:8]
    yeni_soru_icin_temizle(istek_id)

    soru_sonuc, cevap, komut = await ai_yanit_uret(soru, wav_bytes=b"", istek_id=istek_id)
    cevap = cevabi_sigdir(cevap, VARSAYILAN_MAX_PCM, hiz=hiz)

    pcm = b""
    if seslendir and cevap:
        pcm = await metni_pcm_yap(cevap, max_pcm=VARSAYILAN_MAX_PCM, istek_id=istek_id, hiz=hiz)

    durum_state["son_soru"] = soru_sonuc or soru
    durum_state["son_cevap"] = cevap
    hareket_ekle("SORU", f"[{istek_id}][YAZILI] {soru}")

    if komut and komut != "YOK":
        komutu_uygula(komut)
        hareket_ekle("AI", f"[{istek_id}][{komut}] {cevap}")
        if pcm:
            durum_guncelle(ses_pcm=pcm)
    else:
        hareket_ekle("AI", f"[{istek_id}] {cevap}")
        if seslendir and pcm:
            durum_guncelle(tur="HAZIR", ifade="MUTLU", metin=cevap, ses_pcm=pcm)
        else:
            durum_guncelle(tur="HAZIR", ifade="MUTLU", metin=cevap)

    return {
        "ok": True,
        "request_id": istek_id,
        "soru": soru,
        "cevap": cevap,
        "komut": komut,
        "hiz": hiz,
        "ses_bayt": len(pcm),
    }


@app.post("/panel-hareket-temizle")
async def panel_hareket_temizle():
    durum_state["hareketler"].clear()
    durum_state["sohbet_gecmisi"].clear()
    durum_state["son_soru"] = ""
    durum_state["son_cevap"] = ""
    durum_state["son_hata"] = ""
    durum_state["son_kayit_ham_wav"] = b""
    durum_state["son_kayit_temiz_wav"] = b""
    durum_state["son_kayit_saat"] = ""
    durum_state["son_kayit_bilgi"] = ""
    return {"ok": True}


@app.get("/panel-durum")
async def panel_durum():
    return {
        "saat": tr_tam_zaman(),
        "tur": durum_state["tur"],
        "ifade": durum_state["ifade"],
        "metin": durum_state["metin"],
        "tts_hiz": durum_state["tts_hiz"],
        "hafiza_tur": len(hafiza_getir()),
        "olay_saat": durum_state["son_olay_zamani"],
        "son_soru": durum_state["son_soru"],
        "son_cevap": durum_state["son_cevap"],
        "son_hata": durum_state["son_hata"],
        "foto_var": len(kamera_state["jpeg"]) > 0,
        "foto_saat": kamera_state["saat"],
        "kayit_var": len(durum_state["son_kayit_ham_wav"]) > 0,
        "temiz_kayit_var": len(durum_state["son_kayit_temiz_wav"]) > 0,
        "kayit_saat": durum_state["son_kayit_saat"],
        "kayit_bilgi": durum_state["son_kayit_bilgi"],
        "api_hazir": bool(GEMINI_API_KEY),
        "groq_hazir": bool(GROQ_API_KEY),
        "tavily_hazir": bool(TAVILY_API_KEY),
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
  .status-group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .pill {
    padding: 5px 10px; border-radius: 999px; font-size: 11px; font-weight: 700;
    background: var(--card-2); border: 1px solid var(--border); color: var(--muted);
  }
  .pill.HAZIR { background: rgba(16,185,129,0.15); color: #34d399; border-color: rgba(16,185,129,0.4); }
  .pill.ZIL { background: rgba(245,158,11,0.18); color: #fbbf24; border-color: rgba(245,158,11,0.5); }
  .pill.ACIL { background: rgba(239,68,68,0.2); color: #f87171; border-color: rgba(239,68,68,0.5); }
  .pill.ai-ok { color: #38bdf8; border-color: rgba(56,189,248,0.35); }
  .pill.ai-warn { color: #fbbf24; border-color: rgba(251,191,36,0.35); }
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
    flex-wrap: wrap;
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
  button:disabled { opacity: 0.55; cursor: not-allowed; }
  button.active-mode {
    border-color: var(--cyan);
    background: rgba(6,182,212,0.18);
    color: #67e8f9;
  }
  button.primary { background: #0284c7; border-color: #0369a1; color: #fff; }
  button.primary:hover { background: #0369a1; }
  button.success { background: #059669; border-color: #047857; color: #fff; }
  button.success:hover { background: #047857; }
  button.danger { background: rgba(239,68,68,0.16); border-color: rgba(239,68,68,0.45); color: #fca5a5; }
  button.danger:hover { background: rgba(239,68,68,0.28); }
  button.sm { padding: 7px 11px; font-size: 12px; }

  .tab-bar {
    display: flex;
    gap: 6px;
    background: #0b0f17;
    padding: 4px;
    border-radius: 10px;
    border: 1px solid var(--border);
  }
  .tab-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    padding: 7px 12px;
    border-radius: 7px;
    font-size: 12px;
    font-weight: 700;
  }
  .tab-btn:hover { background: rgba(255,255,255,0.04); color: var(--text); border: none; }
  .tab-btn.active {
    background: rgba(6,182,212,0.2);
    color: #67e8f9;
  }

  .speed-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    background: #0b0f17;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 10px;
    margin-bottom: 12px;
  }
  .speed-label { font-size: 12px; color: var(--muted); font-weight: 600; }
  .speed-btns { display: flex; flex-wrap: wrap; gap: 5px; }
  .speed-btn {
    padding: 5px 8px;
    font-size: 11px;
    border-radius: 7px;
  }

  .input-group { display: flex; gap: 8px; margin-bottom: 10px; }
  input[type="text"], input:not([type]) {
    flex: 1;
    background: #0b0f17;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 10px 12px;
    color: var(--text);
    font-size: 13px;
  }
  input:focus { outline: none; border-color: var(--cyan); }

  .check-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
    font-size: 12px;
    color: var(--muted);
  }
  .check-row label {
    display: flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
    color: #cbd5e1;
  }
  .ai-status {
    font-size: 12px;
    color: #38bdf8;
    margin-top: 8px;
    min-height: 16px;
  }

  .active-msg {
    background: var(--card-2);
    border-left: 3px solid var(--cyan);
    padding: 10px 12px;
    border-radius: 8px;
    font-size: 13px;
    margin-bottom: 12px;
    color: #dbeafe;
  }

  .audio-item {
    background: var(--card-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 10px;
  }
  .audio-item:last-child { margin-bottom: 0; }
  .audio-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    font-size: 12px;
    font-weight: 600;
    color: #cbd5e1;
  }
  .audio-head a {
    color: #38bdf8;
    text-decoration: none;
    font-size: 11px;
  }
  .audio-head a:hover { text-decoration: underline; }
  audio {
    width: 100%;
    height: 36px;
    display: block;
  }

  .qa-box {
    background: var(--card-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 12px;
    margin-bottom: 12px;
    font-size: 13px;
  }
  .qa-q {
    color: #fcd34d;
    font-weight: 600;
    margin-bottom: 6px;
  }
  .qa-a {
    color: #e0f2fe;
    line-height: 1.45;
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
  .tag.SORU { background: rgba(251,191,36,0.18); color: #fcd34d; }
  .tag.ZIL { background: rgba(245,158,11,0.2); color: #fbbf24; }
  .tag.ACIL { background: rgba(239,68,68,0.2); color: #f87171; }
  .tag.HATA { background: rgba(239,68,68,0.25); color: #fca5a5; }
  .tag.AI { background: rgba(6,182,212,0.2); color: #22d3ee; }
  .tag.KOMUT { background: rgba(168,85,247,0.22); color: #c084fc; }
  .tag.KAMERA { background: rgba(59,130,246,0.2); color: #60a5fa; }
  .tag.DUYURU { background: rgba(16,185,129,0.2); color: #34d399; }
  .log-body { flex: 1; line-height: 1.4; }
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
      <span id="aiBadge" class="pill ai-ok">Gemini: ...</span>
      <span id="groqBadge" class="pill ai-ok">Groq STT: ...</span>
      <span id="tavilyBadge" class="pill ai-ok">Web Arama: ...</span>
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
          <div class="tab-bar">
            <button id="tabBtnDuyuru" class="tab-btn active" type="button" onclick="tabSec('duyuru')">Sesli Duyuru</button>
            <button id="tabBtnAi" class="tab-btn" type="button" onclick="tabSec('ai')">Yazılı AI Sor</button>
          </div>
          <button class="sm" type="button" onclick="hizliMesaj('Sentio ses sistemi aktif ve hazır.')">Hoparlör Testi</button>
        </div>

        <div class="speed-bar">
          <span class="speed-label">Konuşma Hızı:</span>
          <div class="speed-btns" id="hizButonlari">
            <button class="speed-btn" type="button" data-hiz="0.25" onclick="hizSec(0.25)">0.25x</button>
            <button class="speed-btn" type="button" data-hiz="0.5" onclick="hizSec(0.5)">0.5x</button>
            <button class="speed-btn" type="button" data-hiz="0.75" onclick="hizSec(0.75)">0.75x</button>
            <button class="speed-btn active-mode" type="button" data-hiz="1" onclick="hizSec(1.0)">1.0x</button>
            <button class="speed-btn" type="button" data-hiz="1.25" onclick="hizSec(1.25)">1.25x</button>
            <button class="speed-btn" type="button" data-hiz="1.5" onclick="hizSec(1.5)">1.5x</button>
            <button class="speed-btn" type="button" data-hiz="1.75" onclick="hizSec(1.75)">1.75x</button>
            <button class="speed-btn" type="button" data-hiz="2" onclick="hizSec(2.0)">2.0x</button>
          </div>
        </div>

        <div id="tabDuyuru">
          <div class="input-group">
            <input id="msgInput" placeholder="Örn: Kargoyu kapının önüne bırakabilirsiniz..." onkeydown="if(event.key==='Enter') mesajGonder()" />
            <button class="success" id="btnSeslendir" type="button" onclick="mesajGonder()">Seslendir</button>
          </div>
          <div class="btn-row">
            <button class="sm" type="button" onclick="hizliMesaj('Hoş geldiniz, hemen kapıyı açıyorum.')">Hoş geldiniz</button>
            <button class="sm" type="button" onclick="hizliMesaj('Kargoyu kapının önüne bırakabilirsiniz, teşekkürler.')">Kargoyu bırakın</button>
            <button class="sm" type="button" onclick="hizliMesaj('Şu an müsait değilim, lütfen daha sonra tekrar geliniz.')">Müsait değilim</button>
          </div>
        </div>

        <div id="tabAi" style="display:none;">
          <div class="input-group">
            <input id="aiInput" placeholder="Mikrofon yerine Sentio'ya yazılı soru veya komut yaz..." onkeydown="if(event.key==='Enter') aiYaziliSor()" />
            <button class="primary" id="btnAiSor" type="button" onclick="aiYaziliSor()">Sor</button>
          </div>
          <div class="check-row">
            <label>
              <input id="aiSeslendirChk" type="checkbox" checked />
              Cevabı iç üniteden seslendir
            </label>
            <div class="btn-row" style="align-items:center;">
              <span class="sub" id="hafizaBilgi">Hafıza: 0 tur</span>
              <button class="sm" type="button" onclick="hafizaTemizle()">Hafızayı Sıfırla</button>
            </div>
          </div>
          <div class="btn-row">
            <button class="sm" type="button" onclick="hizliAiSor('Bugün Gaziantep hava durumu nasıl?')">Hava durumu</button>
            <button class="sm" type="button" onclick="hizliAiSor('Beşiktaş son maçı kaç kaç bitti?')">Beşiktaş son maç</button>
            <button class="sm" type="button" onclick="hizliAiSor('Kapıya bak')">Kapıya bak</button>
          </div>
          <div id="aiDurum" class="ai-status"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Sentio Robot Yüzü &amp; Durum Kontrolü</h2>
          <button class="sm" onclick="sifirla()">Uyarıyı Sıfırla</button>
        </div>
        <div class="active-msg" id="durumMetin">Sistem durumu yükleniyor...</div>
        <div class="btn-row">
          <button id="btnNormal" class="sm" onclick="modAyarla('HAZIR','NORMAL','Dinlemek için tuşa basılı tutun', false)">Normal Yüz</button>
          <button id="btnMutlu" class="sm" onclick="modAyarla('HAZIR','MUTLU','Hoş geldiniz!', true)">Misafir Karşılama</button>
          <button id="btnUyku" class="sm" onclick="modAyarla('HAZIR','UYKU','Uyku modu aktif', false)">Uyku Modu</button>
          <button id="btnAcil" class="sm danger" onclick="modAyarla('ACIL','NORMAL','ACİL DURUM YARDIM ÇAĞRISI!', false)">Acil Durum Ekranı</button>
        </div>
      </div>
    </div>

    <div>
      <div class="card">
        <div class="card-head">
          <div>
            <h2>Son Mikrofon Kaydı (PC'den Dinle)</h2>
            <div class="sub" id="kayitBilgi">Henüz ses kaydı gelmedi</div>
          </div>
        </div>
        <div id="kayitBos" class="sub">BOOT tuşuyla konuşup bıraktığında ses kaydın otomatik burada görünür.</div>
        <div id="kayitKutu" style="display:none;">
          <div class="audio-item">
            <div class="audio-head">
              <span>1. ESP32'den Gelen Kayıt</span>
              <a id="hamIndir" href="/son-kayit-ham.wav" download="sentio_ham_kayit.wav">WAV İndir</a>
            </div>
            <audio id="hamAudio" controls preload="none"></audio>
          </div>
          <div class="audio-item" id="temizKutu">
            <div class="audio-head">
              <span>2. Filtrelenmiş Kayıt (Whisper'a Giden)</span>
              <a id="temizIndir" href="/son-kayit-temiz.wav" download="sentio_temiz_kayit.wav">WAV İndir</a>
            </div>
            <audio id="temizAudio" controls preload="none"></audio>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h2>Son Hareketler &amp; Sesli Sohbet</h2>
            <div class="sub">Sorulan sorular, AI yanıtları, zil ve kamera kayıtları</div>
          </div>
          <button class="sm danger" onclick="hareketTemizle()">Temizle</button>
        </div>
        <div id="sonSohbetBox" class="qa-box" style="display:none;">
          <div class="qa-q" id="sonSoruMetin"></div>
          <div class="qa-a" id="sonCevapMetin"></div>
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
let sonKayitSaat = "";
let aktifHiz = 1.0;
let hizYuklendi = false;
let yenileniyor = false;

function escHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function tabSec(sekme) {
  const duyuru = sekme === 'duyuru';
  document.getElementById('tabDuyuru').style.display = duyuru ? 'block' : 'none';
  document.getElementById('tabAi').style.display = duyuru ? 'none' : 'block';
  document.getElementById('tabBtnDuyuru').classList.toggle('active', duyuru);
  document.getElementById('tabBtnAi').classList.toggle('active', !duyuru);
  if (duyuru) {
    document.getElementById('msgInput').focus();
  } else {
    document.getElementById('aiInput').focus();
  }
}

function hizButonlariniGuncelle(hiz) {
  aktifHiz = Number(hiz) || 1.0;
  document.querySelectorAll('#hizButonlari .speed-btn').forEach(btn => {
    const v = Number(btn.getAttribute('data-hiz'));
    btn.classList.toggle('active-mode', Math.abs(v - aktifHiz) < 0.01);
  });
}

async function hizSec(hiz) {
  hizButonlariniGuncelle(hiz);
  try {
    await fetch('/panel-hiz', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ hiz: aktifHiz })
    });
  } catch (e) {}
}

async function hafizaTemizle() {
  await fetch('/panel-hafiza-temizle', { method: 'POST' });
  document.getElementById('aiDurum').textContent = 'Sohbet hafızası sıfırlandı.';
  yenile();
}

async function yenile() {
  if (yenileniyor || document.hidden) return;
  yenileniyor = true;
  try {
    const r = await fetch('/panel-durum');
    const d = await r.json();

    if (!hizYuklendi && d.tts_hiz) {
      hizButonlariniGuncelle(d.tts_hiz);
      hizYuklendi = true;
    }

    const badge = document.getElementById('durumBadge');
    badge.textContent = d.tur + ' (' + d.ifade + ')';
    badge.className = 'pill ' + d.tur;

    const aiBadge = document.getElementById('aiBadge');
    if (d.api_hazir) {
      aiBadge.textContent = 'Gemini: ' + d.model;
      aiBadge.className = 'pill ai-ok';
    } else {
      aiBadge.textContent = 'Gemini Anahtarı Yok!';
      aiBadge.className = 'pill ai-err';
    }

    const groqBadge = document.getElementById('groqBadge');
    groqBadge.textContent = d.groq_hazir ? 'Groq STT: Aktif' : 'Groq STT: Yedek Mod';
    groqBadge.className = d.groq_hazir ? 'pill ai-ok' : 'pill ai-warn';

    const tavilyBadge = document.getElementById('tavilyBadge');
    tavilyBadge.textContent = d.tavily_hazir ? 'Web: Google + Tavily' : 'Web: Google Arama';
    tavilyBadge.className = 'pill ai-ok';

    document.getElementById('saatBilgi').textContent = 'Sunucu Saati: ' + d.saat;
    document.getElementById('durumMetin').textContent = 'Aktif Ekran Mesajı: ' + d.metin;
    document.getElementById('hafizaBilgi').textContent = 'Hafıza: ' + (d.hafiza_tur || 0) + ' tur';

    const kayitBos = document.getElementById('kayitBos');
    const kayitKutu = document.getElementById('kayitKutu');
    const temizKutu = document.getElementById('temizKutu');
    if (d.kayit_var) {
      kayitBos.style.display = 'none';
      kayitKutu.style.display = 'block';
      document.getElementById('kayitBilgi').textContent = (d.kayit_saat || '') + ' — ' + (d.kayit_bilgi || '');
      temizKutu.style.display = d.temiz_kayit_var ? 'block' : 'none';

      if (d.kayit_saat && d.kayit_saat !== sonKayitSaat) {
        sonKayitSaat = d.kayit_saat;
        const ts = Date.now();
        const hamEl = document.getElementById('hamAudio');
        hamEl.src = '/son-kayit-ham.wav?t=' + ts;
        hamEl.load();
        document.getElementById('hamIndir').href = '/son-kayit-ham.wav?t=' + ts;

        if (d.temiz_kayit_var) {
          const temizEl = document.getElementById('temizAudio');
          temizEl.src = '/son-kayit-temiz.wav?t=' + ts;
          temizEl.load();
          document.getElementById('temizIndir').href = '/son-kayit-temiz.wav?t=' + ts;
        }
      }
    } else {
      sonKayitSaat = "";
      kayitBos.style.display = 'block';
      kayitKutu.style.display = 'none';
      document.getElementById('kayitBilgi').textContent = 'Henüz ses kaydı gelmedi';
    }

    const qaBox = document.getElementById('sonSohbetBox');
    if (d.son_soru) {
      qaBox.style.display = 'block';
      document.getElementById('sonSoruMetin').textContent = 'Soru: ' + d.son_soru;
      document.getElementById('sonCevapMetin').textContent = 'Sentio: ' + (d.son_cevap || '');
    } else {
      qaBox.style.display = 'none';
    }

    document.getElementById('btnNormal').classList.toggle('active-mode', d.tur === 'HAZIR' && d.ifade === 'NORMAL');
    document.getElementById('btnMutlu').classList.toggle('active-mode', d.tur === 'HAZIR' && d.ifade === 'MUTLU');
    document.getElementById('btnUyku').classList.toggle('active-mode', d.tur === 'HAZIR' && d.ifade === 'UYKU');

    const ul = document.getElementById('hareketListe');
    if (d.hareketler && d.hareketler.length > 0) {
      ul.innerHTML = d.hareketler.map(h => `
        <li class="log-item">
          <span class="tag ${escHtml(h.tur)}">${escHtml(h.tur)}</span>
          <div class="log-body">
            <div>${escHtml(h.aciklama)}</div>
            <div class="log-time">${escHtml(h.zaman)}</div>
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
  } catch (e) {
  } finally {
    yenileniyor = false;
  }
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

async function modAyarla(tur, ifade, metin, seslendir) {
  document.getElementById('durumMetin').textContent = 'Uygulanıyor: ' + metin;
  await fetch('/panel-ifade', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tur, ifade, metin, seslendir, hiz: aktifHiz })
  });
  yenile();
}

async function mesajGonder() {
  const inp = document.getElementById('msgInput');
  const metin = inp.value.trim();
  if (!metin) return;
  const btn = document.getElementById('btnSeslendir');
  btn.disabled = true;
  try {
    await fetch('/panel-mesaj', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ metin, hiz: aktifHiz })
    });
    inp.value = '';
    yenile();
  } finally {
    btn.disabled = false;
  }
}

async function hizliMesaj(metin) {
  await fetch('/panel-mesaj', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ metin, hiz: aktifHiz })
  });
  yenile();
}

async function aiYaziliSor() {
  const inp = document.getElementById('aiInput');
  const soru = inp.value.trim();
  if (!soru) return;

  const btn = document.getElementById('btnAiSor');
  const durum = document.getElementById('aiDurum');
  const seslendir = document.getElementById('aiSeslendirChk').checked;

  btn.disabled = true;
  durum.textContent = 'Sentio düşünüyor...';
  try {
    const r = await fetch('/panel-yazili-sor', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ soru, seslendir, hiz: aktifHiz })
    });
    const d = await r.json();
    if (d.ok) {
      inp.value = '';
      durum.textContent = 'Sentio (' + d.hiz + 'x): ' + (d.cevap || '');
      yenile();
    } else {
      durum.textContent = 'Hata: ' + (d.hata || 'Yanıt alınamadı');
    }
  } catch (e) {
    durum.textContent = 'Bağlantı hatası oluştu.';
  } finally {
    btn.disabled = false;
  }
}

function hizliAiSor(soru) {
  document.getElementById('aiInput').value = soru;
  aiYaziliSor();
}

async function hareketTemizle() {
  await fetch('/panel-hareket-temizle', { method: 'POST' });
  yenile();
}

setInterval(yenile, 1500);
document.addEventListener('visibilitychange', () => { if (!document.hidden) yenile(); });
yenile();
</script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "10000")),
        timeout_keep_alive=30,
    )
