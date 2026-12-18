import asyncio
import base64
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
THINKING_SEVIYE = os.environ.get("GEMINI_THINKING_LEVEL", "LOW").strip().upper()

EMEKLI_MODELLER = {
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
}

ADAY_MODELLER: list[str] = []
for m in [ENV_MODEL, "gemini-2.5-flash", "gemini-3.5-flash", "gemini-3-flash-preview"]:
    if m and m not in EMEKLI_MODELLER and m not in ADAY_MODELLER:
        ADAY_MODELLER.append(m)

AKTIF_MODEL = ADAY_MODELLER[0] if ADAY_MODELLER else "gemini-2.5-flash"
MODEL_COOLDOWN: dict[str, float] = {}
_GEMINI_KESIF_ZAMANI = 0.0

_GROQ_MODELLER: list[str] = []
_GROQ_KESIF_ZAMANI = 0.0
_GROQ_YASAKLI: set[str] = set()

TTS_SES_ADI = os.environ.get("TTS_VOICE", "tr-TR-AhmetNeural").strip()
TTS_SAMPLE_RATE = 16000
VARSAYILAN_MAX_PCM = 960000
KARAKTER_PER_SANIYE = 20
MAX_AI_KARAKTER = 360
IDLE_METIN = "Konuşmak için ekrana dokun"
ANLASILMADI_MESAJI = "Seni tam anlayamadım, tekrar söyler misin?"
SUNUCU_GECIKTI_MESAJI = "Şu an bağlantıda kısa bir gecikme var, birazdan tekrar sorar mısın?"

HIZLI_REPLI_METINLERI = {
    "acilis": "Merhaba! Akıllı ev robotu Sentio hizmetinizde.",
    "goz":    "Ayy! Gözüme geldi!",
    "sev":    "Çok teşekkürler, harikasın!",
    "gidik":  "Haha, gıdıklanıyorum!",
    "uyku":   "Ben biraz dinleniyorum, ihtiyacın olursa ekrana dokun.",
    "uyan":   "Tekrar buradayım, seni dinliyorum!",
    "sistem": "Sistem aktif, her şey yolunda.",
}
HIZLI_SES_CACHE: dict[tuple[str, float], bytes] = {}

GECERLI_KOMUTLAR = {
    "FOTO_CEK",
    "MOD_UYKU",
    "MOD_MUTLU",
    "MOD_NORMAL",
    "ZIL_CAL",
    "ACIL_DURUM",
    "SIFIRLA",
}

MAX_HAFIZA_TUR = 6
HAFIZA_SURESI_SN = 1200
TR_TZ = timezone(timedelta(hours=3))
AYLAR = [
    "", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]
GUNLER = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]


def tr_saat() -> str:
    return datetime.now(TR_TZ).strftime("%H:%M")


def tr_tam_zaman() -> str:
    return datetime.now(TR_TZ).strftime("%d.%m.%Y %H:%M:%S")


def tr_tarih_kisa() -> str:
    s = datetime.now(TR_TZ)
    return f"{s.day} {AYLAR[s.month]} {s.year}"


def tr_ay_yil() -> str:
    s = datetime.now(TR_TZ)
    return f"{AYLAR[s.month]} {s.year}"


def tr_tarih_uzun() -> str:
    s = datetime.now(TR_TZ)
    return f"{tr_tarih_kisa()} {GUNLER[s.weekday()]}, saat {s.strftime('%H:%M')}"


def header_metin_kodla(metin: str) -> str:
    return urllib.parse.quote(" ".join(metin.split())[:320], safe=" .,!?:-_()")


def hiz_degerini_sinirla(hiz) -> float:
    try:
        v = float(hiz)
    except (TypeError, ValueError):
        return 1.0
    return max(0.25, min(2.0, round(v, 2)))


def hiz_to_edge_rate(hiz: float) -> str:
    return f"{int(round((hiz_degerini_sinirla(hiz) - 1.0) * 100)):+d}%"


# ==================== SISTEM DURUMU, HAFIZA VE ESP32 YANKI KILIDI ====================
durum_state = {
    "id": 1,
    "tur": "HAZIR",
    "ifade": "NORMAL",
    "metin": IDLE_METIN,
    "ses_var": False,
    "bekleyen_pcm": b"",
    "tts_hiz": 1.0,
    "son_olay_zamani": "",
    "son_zil_ts": 0.0,
    "son_acil_ts": 0.0,
    "son_soru": "",
    "son_cevap": "",
    "son_cevap_zamani": 0.0,
    "son_esp_metin": "",
    "esp_ses_kuyruk_zamani": 0.0,
    "esp_konusma_bitis": 0.0,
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
    "id": 0,
    "jpeg": b"",
    "saat": "",
    "istek": False,
    "son_yukleme_ts": 0.0,
    "son_istek_ts": 0.0,
}


def esp_mesgul_bilgi() -> tuple[bool, float]:
    simdi = time.time()
    if simdi < durum_state["esp_konusma_bitis"]:
        return True, round(durum_state["esp_konusma_bitis"] - simdi, 1)
    kuyruk_t = durum_state["esp_ses_kuyruk_zamani"]
    if durum_state["ses_var"] and kuyruk_t > 0.0 and (simdi - kuyruk_t) < 6.5:
        tahmini = (len(durum_state["bekleyen_pcm"]) // 2) / float(TTS_SAMPLE_RATE)
        return True, round(max(1.0, tahmini + 1.5), 1)
    return False, 0.0


def _kelimeleri_al(metin: str) -> list[str]:
    temiz = re.sub(r"[^a-zçğıöşü0-9\s]", " ", (metin or "").lower())
    return [w for w in temiz.split() if len(w) >= 2]


def kendi_sesi_mi(transkript: str) -> bool:
    if not transkript:
        return False
    simdi = time.time()
    son_t = durum_state.get("son_cevap_zamani", 0.0)
    if (simdi - son_t) > 18.0 and simdi > (durum_state.get("esp_konusma_bitis", 0.0) + 4.0):
        return False

    t_kel = _kelimeleri_al(transkript)
    if not t_kel:
        return False
    t_str = " ".join(t_kel)
    soru_kelimeleri = {"ne", "kaç", "kim", "nerede", "nasıl", "neden", "hangi", "peki", "mi", "mı", "mu", "mü"}

    for kaynak in (durum_state.get("son_cevap", ""), durum_state.get("son_esp_metin", "")):
        c_kel = _kelimeleri_al(kaynak)
        if not c_kel:
            continue
        c_str = " ".join(c_kel)
        if len(t_str) >= 10 and t_str in c_str:
            return True

        if any((w in soru_kelimeleri and w not in c_kel) for w in t_kel):
            continue

        eslesen = 0
        for w in t_kel:
            if w in c_kel or (len(w) >= 4 and any(cw.startswith(w[:4]) or w.startswith(cw[:4]) for cw in c_kel if len(cw) >= 4)):
                eslesen += 1
        if (eslesen / float(len(t_kel))) >= 0.65:
            return True

    return False


def hafiza_getir() -> list[dict]:
    simdi = time.time()
    gecerli = [h for h in durum_state["sohbet_gecmisi"] if (simdi - h.get("zaman", 0.0)) <= HAFIZA_SURESI_SN][-MAX_HAFIZA_TUR:]
    durum_state["sohbet_gecmisi"] = gecerli
    return list(gecerli)


def hafizaya_ekle(soru: str, cevap: str, guncel: bool = False, ana_konu: str = ""):
    s, c = (soru or "").strip(), (cevap or "").strip()
    if not s or not c or c in (ANLASILMADI_MESAJI, SUNUCU_GECIKTI_MESAJI):
        return
    gecmis = hafiza_getir()
    gecmis.append({"soru": s[:220], "cevap": c[:320], "konu": (ana_konu or s)[:160], "zaman": time.time(), "guncel": bool(guncel)})
    durum_state["sohbet_gecmisi"] = gecmis[-MAX_HAFIZA_TUR:]


def hareket_ekle(tur: str, aciklama: str):
    durum_state["hareketler"].insert(0, {"zaman": tr_tam_zaman(), "tur": tur, "aciklama": aciklama})
    del durum_state["hareketler"][30:]


def durum_guncelle(tur: str | None = None, ifade: str | None = None, metin: str | None = None, ses_pcm: bytes | None = None):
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
        durum_state["esp_ses_kuyruk_zamani"] = time.time()
        if metin:
            durum_state["son_esp_metin"] = metin
            durum_state["son_cevap_zamani"] = time.time()
    else:
        durum_state["bekleyen_pcm"] = b""
        durum_state["ses_var"] = False
        durum_state["esp_ses_kuyruk_zamani"] = 0.0


def yeni_soru_icin_temizle(istek_id: str):
    durum_state["aktif_istek_id"] = istek_id
    durum_state["bekleyen_pcm"] = b""
    durum_state["ses_var"] = False
    durum_state["esp_ses_kuyruk_zamani"] = 0.0
    durum_state["son_yanit_pcm"] = b""
    durum_state["son_yanit_metin"] = ""


# ==================== TURKCE TELAFFUZ & TTS NORMALIZASYON MOTORU ====================
def _sayi_yon_eki(n: int) -> str:
    """Turkce unlu uyumuna gore skor ekini uretir (0'a, 1'e, 2'ye, 6'ya, 10'a...)."""
    if n == 0:
        return "0'a"
    if n == 10:
        return "10'a"
    son = n % 10
    ekler = {0: "'a", 1: "'e", 2: "'ye", 3: "'e", 4: "'e", 5: "'e", 6: "'ya", 7: "'ye", 8: "'e", 9: "'a"}
    return f"{n}{ekler.get(son, chr(39) + 'e')}"


def tts_metni_hazirla(metin: str) -> str:
    """Ekranda temiz duran metni Edge-TTS'in dogal ve hatasiz okuyacagi Turkce forma cevirir."""
    t = (metin or "").strip()
    if not t:
        return ""

    t = re.sub(r"\[KOMUT:[A-Z_]+\]", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", t)
    t = re.sub(r"https?://\S+|www\.\S+", "", t)
    t = re.sub(r"[\U00010000-\U0010FFFF\u2600-\u27BF]+", " ", t)

    t = re.sub(r"(-?\d+(?:[.,]\d+)?)\s*°\s*[Cc]\b", r"\1 derece", t)
    t = re.sub(r"(-?\d+(?:[.,]\d+)?)\s*°\s*[Ff]\b", r"\1 fahrenhayt", t)
    t = t.replace("°", " derece ")
    t = re.sub(r"%\s*(\d+(?:[.,]\d+)?)", r"yüzde \1", t)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*%", r"yüzde \1", t)
    t = re.sub(r"₺\s*(\d+(?:[.,]\d+)?)", r"\1 Türk lirası", t)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*₺", r"\1 Türk lirası", t)
    t = re.sub(r"\$\s*(\d+(?:[.,]\d+)?)", r"\1 dolar", t)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*\$", r"\1 dolar", t)
    t = re.sub(r"€\s*(\d+(?:[.,]\d+)?)", r"\1 avro", t)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*€", r"\1 avro", t)
    t = re.sub(r"\bTL\b", "Türk lirası", t)
    t = re.sub(r"\bUSD\b", "dolar", t)
    t = re.sub(r"\bEUR\b", "avro", t)

    mac_baglami = any(k in t.lower() for k in ("maç", "skor", "yendi", "yenildi", "kazandı", "berabere", "mağlup", "galip", "derbi", "gol", "lig", "penaltı"))
    if mac_baglami:
        def _skor_degis(m):
            return f"{_sayi_yon_eki(int(m.group(1)))} {int(m.group(2))}"
        t = re.sub(r"\b([0-9]|1[0-9])\s*[-–]\s*([0-9]|1[0-9])\b", _skor_degis, t)

    birimler = [
        (r"\bkm\s*/\s*(?:s|sa|h)\b", "kilometre saat"),
        (r"\bm\s*/\s*s\b", "metre saniye"),
        (r"\b(\d+(?:[.,]\d+)?)\s*dk\.?\b", r"\1 dakika"),
        (r"\b(\d+(?:[.,]\d+)?)\s*sn\.?\b", r"\1 saniye"),
        (r"\b(\d+(?:[.,]\d+)?)\s*sa\.?\b", r"\1 saat"),
        (r"\b(\d+(?:[.,]\d+)?)\s*kg\.?\b", r"\1 kilogram"),
        (r"\b(\d+(?:[.,]\d+)?)\s*gr\.?\b", r"\1 gram"),
        (r"\b(\d+(?:[.,]\d+)?)\s*cm\.?\b", r"\1 santimetre"),
        (r"\b(\d+(?:[.,]\d+)?)\s*mm\.?\b", r"\1 milimetre"),
        (r"\b(\d+(?:[.,]\d+)?)\s*km\.?\b", r"\1 kilometre"),
        (r"\b(\d+(?:[.,]\d+)?)\s*m\b", r"\1 metre"),
    ]
    for pat, rep in birimler:
        t = re.sub(pat, rep, t, flags=re.IGNORECASE)

    terimler = [
        (r"\bProf\.\s*", "Profesör "),
        (r"\bDoç\.\s*", "Doçent "),
        (r"\bDr\.\s*", "Doktor "),
        (r"\bAv\.\s*", "Avukat "),
        (r"\bvs\.?\b", "vesaire"),
        (r"\bvb\.?\b", "ve benzeri"),
        (r"\börn\.?\b", "örneğin"),
        (r"\byy\.?\b", "yüzyıl"),
        (r"\bWi-?Fi\b", "Vayfay"),
        (r"\bESP32\b", "E S P 32"),
        (r"\bAI\b", "yapay zekâ"),
        (r"\bTTS\b", "seslendirme"),
        (r"\bSTT\b", "ses tanıma"),
        (r"\bLED\b", "led"),
        (r"\bGPS\b", "ci pi es"),
        (r"\bUSB\b", "u s b"),
    ]
    for pat, rep in terimler:
        t = re.sub(pat, rep, t, flags=re.IGNORECASE)

    t = re.sub(r"(?<!\d\.)(?<!\.)\b(\d+)\.(\d{1,2})\b(?!\.\d)", r"\1,\2", t)
    t = t.replace("...", ".").replace("…", ".")
    t = re.sub(r"[()\[\]\"“”`*_#>~]", " ", t)
    t = re.sub(r"(?<!\d):|:(?!\d)", ", ", t)
    t = t.replace(";", ", ")
    t = re.sub(r"\s+([,.!?])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


# ==================== SES ISLEME (ESP32 HAM + TARAYICI MIKROFON) ====================
def pcm_on_isle(pcm_bytes: bytes, sample_rate: int = 16000) -> tuple[bytes, float]:
    n = len(pcm_bytes) & ~1
    if n < 1600:
        return b"", 0.0
    samples = np.frombuffer(pcm_bytes[:n], dtype="<i2").astype(np.float32)
    samples -= float(np.mean(samples))
    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms < 8.0:
        return b"", rms
    return np.clip(samples, -32767.0, 32767.0).astype("<i2").tobytes(), rms


def tarayici_pcm_hazirla(pcm_bytes: bytes) -> tuple[bytes, float]:
    n = len(pcm_bytes) & ~1
    if n < 1600:
        return b"", 0.0
    samples = np.frombuffer(pcm_bytes[:n], dtype="<i2").astype(np.float32)
    samples -= float(np.mean(samples))
    rms = float(np.sqrt(np.mean(samples * samples)))
    peak = float(np.max(np.abs(samples)))
    if rms < 18.0 or peak < 120.0:
        return b"", rms
    ref = float(np.percentile(np.abs(samples), 99.5))
    if ref > 50.0:
        kazanc = min(4.0, 23000.0 / ref)
        if kazanc > 1.05 or kazanc < 0.95:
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
    while bas + 2 <= n and abs(int.from_bytes(pcm_bytes[bas:bas + 2], "little", signed=True)) <= esik:
        bas += 2
    son = n
    while son - 2 > bas and abs(int.from_bytes(pcm_bytes[son - 2:son], "little", signed=True)) <= esik:
        son -= 2
    bas = max(0, (bas - 960) & ~1)
    son = min(n, (son + 1600) & ~1)
    return pcm_bytes[bas:son] if son - bas >= 1600 else pcm_bytes[:n]


def mp3_bytes_to_pcm(mp3_bytes: bytes, hedef_hz: int = TTS_SAMPLE_RATE) -> bytes:
    resampler = av.AudioResampler(format="s16", layout="mono", rate=hedef_hz)
    out_buf = bytearray()
    with av.open(io.BytesIO(mp3_bytes), format="mp3") as container:
        for frame in container.decode(audio=0):
            res = resampler.resample(frame)
            for rf in (res if isinstance(res, list) else ([res] if res else [])):
                out_buf.extend(rf.to_ndarray().astype("<i2", copy=False).tobytes())
        flushed = resampler.resample(None)
        if flushed:
            for rf in (flushed if isinstance(flushed, list) else [flushed]):
                out_buf.extend(rf.to_ndarray().astype("<i2", copy=False).tobytes())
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
    sinir_karakter = min(MAX_AI_KARAKTER, int(saniye * KARAKTER_PER_SANIYE * hiz_degerini_sinirla(hiz)))
    return kisalt_cumle(metin, max(70, sinir_karakter))


async def _edge_mp3_al(metin: str, hiz: float = 1.0) -> bytearray:
    mp3_buf = bytearray()
    communicate = edge_tts.Communicate(metin, TTS_SES_ADI, rate=hiz_to_edge_rate(hiz))
    async for parca in communicate.stream():
        if parca["type"] == "audio":
            mp3_buf.extend(parca["data"])
    return mp3_buf


async def metni_pcm_yap(metin: str, max_pcm: int = 0, istek_id: str = "", hiz: float | None = None) -> bytes:
    hedef_hiz = hiz_degerini_sinirla(durum_state["tts_hiz"] if hiz is None else hiz)
    okunacak = tts_metni_hazirla(metin)
    if not okunacak:
        return b""
    try:
        mp3_buf = bytearray()
        for idx, d_hiz in enumerate([hedef_hiz, 0.5 if hedef_hiz < 0.5 else hedef_hiz]):
            try:
                mp3_buf = await asyncio.wait_for(_edge_mp3_al(okunacak, hiz=d_hiz), timeout=14.0)
                if len(mp3_buf) >= 100:
                    break
            except Exception as edge_err:
                print(f"[{istek_id}][EDGE-TTS #{idx + 1} ({d_hiz}x)] {edge_err!r}")
                mp3_buf = bytearray()

        if len(mp3_buf) < 100:
            def _gtts_ram() -> bytes:
                from gtts import gTTS
                b = io.BytesIO()
                gTTS(text=okunacak, lang="tr", slow=(hedef_hiz <= 0.8)).write_to_fp(b)
                return b.getvalue()
            mp3_buf = bytearray(await asyncio.wait_for(asyncio.to_thread(_gtts_ram), timeout=20.0))

        pcm_veri = await asyncio.to_thread(mp3_bytes_to_pcm, bytes(mp3_buf), TTS_SAMPLE_RATE)
        if max_pcm > 0 and len(pcm_veri) > max_pcm:
            pcm_veri = pcm_veri[: (max_pcm & ~1)]
        return pcm_veri
    except Exception as e:
        print(f"[{istek_id}][TTS HATA] {e!r}")
        return b""


async def _hizli_sesleri_onhazirla():
    for kod in ("acilis", "goz", "sev", "gidik"):
        try:
            hiz = hiz_degerini_sinirla(durum_state["tts_hiz"])
            anahtar = (kod, hiz)
            if anahtar not in HIZLI_SES_CACHE:
                pcm = await metni_pcm_yap(HIZLI_REPLI_METINLERI[kod], max_pcm=220000, istek_id=f"warm-{kod}", hiz=hiz)
                if pcm:
                    HIZLI_SES_CACHE[anahtar] = pcm
                    print(f"[TTS-WARM] {kod} hazir ({len(pcm)} byte)")
        except Exception as e:
            print(f"[TTS-WARM {kod} HATA] {e}")


@app.on_event("startup")
async def _uygulama_baslangic():
    asyncio.create_task(_hizli_sesleri_onhazirla())


# ==================== GROQ WHISPER + HAYALET FILTRESI + GEMINI STT ====================
WHISPER_HAYALETLER = (
    "altyazı",
    "izlediğiniz için teşekkür",
    "abone olmayı unutmayın",
    "kanalıma abone",
    "beğenmeyi unutmayın",
    "yayını beğen",
    "çeviri:",
    "seslendirme:",
    "müzik",
)


def tekrarli_hayalet_mi(metin: str) -> bool:
    parcalar = re.findall(r"[a-zçğıöşü0-9]+", (metin or "").lower())
    if len(parcalar) >= 4:
        if len(set(parcalar)) <= 2:
            return True
        en_cok = max(parcalar.count(w) for w in set(parcalar))
        if en_cok >= 3 and (en_cok / float(len(parcalar))) >= 0.60:
            return True
    return False


def transkript_gecerli_mi(metin: str) -> bool:
    if not metin:
        return False
    t = metin.strip().lower()
    if len(re.sub(r"[^a-zçğıöşü0-9]", "", t)) < 2:
        return False
    if any(h in t for h in WHISPER_HAYALETLER) and len(t) < 48:
        return False
    if tekrarli_hayalet_mi(t):
        return False
    return True


async def groq_ses_coz(wav_bytes: bytes, istek_id: str = "") -> tuple[str, bool, bool]:
    if not GROQ_API_KEY:
        return "", False, True

    def _transcribe(model_adi: str) -> tuple[str, bool]:
        boundary = f"----SentioBoundary{uuid.uuid4().hex}"
        crlf = b"\r\n"
        body = bytearray()
        body.extend(f"--{boundary}".encode() + crlf)
        body.extend(b'Content-Disposition: form-data; name="file"; filename="soru.wav"' + crlf)
        body.extend(b"Content-Type: audio/wav" + crlf + crlf + wav_bytes + crlf)
        for k, v in [("model", model_adi), ("language", "tr"), ("temperature", "0"), ("response_format", "verbose_json")]:
            body.extend(f"--{boundary}".encode() + crlf)
            body.extend(f'Content-Disposition: form-data; name="{k}"'.encode() + crlf + crlf)
            body.extend(v.encode("utf-8") + crlf)
        body.extend(f"--{boundary}--".encode() + crlf)

        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            data=bytes(body),
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": f"multipart/form-data; boundary={boundary}", "User-Agent": "SentioAssistant/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=18.0) as resp:
            if resp.status == 200:
                veri = json.loads(resp.read().decode("utf-8"))
                metin = str(veri.get("text", "")).strip()
                segler = veri.get("segments") or []
                dusuk_guven = False
                if segler:
                    ort_logprob = sum(float(s.get("avg_logprob", -0.3)) for s in segler) / len(segler)
                    max_no_speech = max(float(s.get("no_speech_prob", 0.0)) for s in segler)
                    max_cr = max(float(s.get("compression_ratio", 1.0)) for s in segler)
                    print(f"[{istek_id}][WHISPER] metin='{metin}' lp={ort_logprob:.2f} ns={max_no_speech:.2f} cr={max_cr:.2f}")
                    if ort_logprob < -0.60 or max_no_speech > 0.50 or max_cr > 2.35:
                        dusuk_guven = True
                if not transkript_gecerli_mi(metin):
                    return "", True
                return metin, dusuk_guven
        raise RuntimeError(f"Groq STT HTTP {resp.status}")

    for model_adi in ("whisper-large-v3", "whisper-large-v3-turbo"):
        try:
            metin, dusuk = await asyncio.to_thread(_transcribe, model_adi)
            return metin, True, dusuk
        except Exception as e:
            print(f"[{istek_id}][GROQ STT {model_adi} HATA] {e}")
            await asyncio.sleep(0.3)
    return "", False, True


async def gemini_ses_coz(wav_bytes: bytes, istek_id: str = "") -> str:
    if not GEMINI_API_KEY or not wav_bytes:
        return ""

    def _run() -> str:
        client = gemini_istemcisi()
        gemini_modellerini_kesfet(client, zorla=False)
        for model_adi in modelleri_sirala()[:2]:
            try:
                yanit = client.models.generate_content(
                    model=model_adi,
                    contents=[
                        types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                        (
                            "Bu ses kaydı akıllı ev asistanı Sentio'ya konuşan bir kullanıcıya aittir; arka planda hışırtı olabilir. "
                            "Sadece konuşan kişinin söylediği Türkçe cümleyi doğru imla ve noktalama ile yaz. "
                            "Yorum veya açıklama ekleme; anlaşılır insan konuşması yoksa tamamen boş bırak."
                        ),
                    ],
                    config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=512),
                )
                metin = temiz_ses_metni(yanit.text or "")
                if transkript_gecerli_mi(metin):
                    print(f"[{istek_id}][GEMINI-STT] model={model_adi} metin='{metin}'")
                    return metin
            except Exception as e:
                h = str(e).lower()
                print(f"[{istek_id}][GEMINI-STT {model_adi} HATA] {e}")
                if "404" in h or "not_found" in h or "not found" in h:
                    EMEKLI_MODELLER.add(model_adi)
                    if model_adi in ADAY_MODELLER:
                        ADAY_MODELLER.remove(model_adi)
                elif "429" in h or "resource_exhausted" in h or "quota" in h:
                    MODEL_COOLDOWN[model_adi] = time.time() + 120
        return ""

    try:
        return await asyncio.wait_for(asyncio.to_thread(_run), timeout=14.0)
    except Exception:
        return ""


async def sesi_metne_cevir(wav_bytes: bytes, ham_wav: bytes = b"", istek_id: str = "") -> tuple[str, bool]:
    transkript, stt_ok, dusuk_guven = await groq_ses_coz(wav_bytes, istek_id=istek_id)
    if (dusuk_guven or not transkript) and GEMINI_API_KEY:
        gem_metin = await gemini_ses_coz(wav_bytes or ham_wav, istek_id=istek_id)
        if gem_metin:
            transkript = gem_metin
            stt_ok = True
    return transkript, stt_ok


def _groq_modellerini_getir(zorla: bool = False) -> list[str]:
    global _GROQ_MODELLER, _GROQ_KESIF_ZAMANI
    simdi = time.time()
    if not GROQ_API_KEY:
        return []
    if not zorla and _GROQ_MODELLER and (simdi - _GROQ_KESIF_ZAMANI) < 600:
        return [m for m in _GROQ_MODELLER if m not in _GROQ_YASAKLI]

    try:
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "User-Agent": "SentioAssistant/1.0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            if resp.status == 200:
                yasak = ("whisper", "tts", "guard", "safeguard", "prompt-guard", "playai", "orpheus", "compound", "embed", "vision", "canopylabs", "audio", "speech", "allam", "distil")
                bulunan = [
                    str(item.get("id", "")).strip()
                    for item in json.loads(resp.read().decode("utf-8")).get("data", [])
                    if item.get("id") and item.get("active", True)
                    and str(item.get("id")).strip() not in _GROQ_YASAKLI
                    and not any(y in str(item.get("id")).lower() for y in yasak)
                ]
                def oncelik(isim: str) -> tuple[int, str]:
                    l = isim.lower()
                    if "llama-4" in l or "llama-3.3" in l: return (0, isim)
                    if "llama-3" in l or "llama" in l: return (1, isim)
                    if "kimi" in l or "gemma" in l or "mixtral" in l: return (2, isim)
                    if "qwen" in l: return (3, isim)
                    return (4, isim)
                bulunan.sort(key=oncelik)
                if bulunan:
                    _GROQ_MODELLER = bulunan[:6]
                    _GROQ_KESIF_ZAMANI = simdi
                    print(f"[GROQ KESIF] Aktif modeller: {_GROQ_MODELLER}")
    except Exception as e:
        print(f"[GROQ KESIF HATA] {e}")
    return [m for m in _GROQ_MODELLER if m not in _GROQ_YASAKLI]


async def groq_metin_yanitla(soru: str, sistem_talimati: str, gecmis: list[dict] | None = None, istek_id: str = "") -> tuple[str, str]:
    if not GROQ_API_KEY or not soru:
        return "", "GROQ_API_KEY yok"

    def _chat() -> tuple[str, str]:
        hatalar = []
        mesajlar = [{"role": "system", "content": sistem_talimati}]
        for h in (gecmis or []):
            mesajlar.append({"role": "user", "content": h["soru"]})
            mesajlar.append({"role": "assistant", "content": h["cevap"]})
        mesajlar.append({"role": "user", "content": soru})

        modeller = _groq_modellerini_getir(zorla=False) or _groq_modellerini_getir(zorla=True)
        for groq_model in modeller:
            for ceza_aktif in (True, False):
                try:
                    govde = {"model": groq_model, "messages": mesajlar, "temperature": 0.35, "max_tokens": 700}
                    if ceza_aktif:
                        govde["frequency_penalty"] = 0.4
                        govde["presence_penalty"] = 0.2
                    req = urllib.request.Request(
                        "https://api.groq.com/openai/v1/chat/completions",
                        data=json.dumps(govde).encode("utf-8"),
                        headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json", "User-Agent": "SentioAssistant/1.0"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=14.0) as resp:
                        if resp.status == 200:
                            sec = json.loads(resp.read().decode("utf-8")).get("choices") or []
                            if sec:
                                yanit = (sec[0].get("message", {}).get("content", "") or "").strip()
                                if yanit:
                                    print(f"[{istek_id}][GROQ] model={groq_model} OK")
                                    return yanit, ""
                    break
                except urllib.error.HTTPError as http_err:
                    detay = ""
                    try:
                        detay = http_err.read().decode("utf-8", errors="ignore")[:100]
                    except Exception:
                        pass
                    if http_err.code == 400 and ceza_aktif:
                        continue
                    if http_err.code == 404:
                        _GROQ_YASAKLI.add(groq_model)
                    h = f"{groq_model}: HTTP {http_err.code} {detay}"
                    hatalar.append(h)
                    print(f"[{istek_id}][GROQ YEDEK] {h}")
                    break
                except Exception as err:
                    h = f"{groq_model}: {type(err).__name__}: {str(err)[:80]}"
                    hatalar.append(h)
                    print(f"[{istek_id}][GROQ YEDEK] {h}")
                    break
        return "", " | ".join(hatalar)[:240]

    try:
        return await asyncio.to_thread(_chat)
    except Exception as e:
        return "", str(e)


# ==================== GUNCEL WEB ARAMA ====================
def takip_sorusu_mu(metin: str, gecmis: list[dict]) -> bool:
    if not metin or not gecmis:
        return False
    m = metin.strip().lower()
    ipuclari = (
        "peki", "golleri", "kimler attı", "kim attı", "onun", "bunun", "o maç", "bu maç",
        "sonraki maç", "nerede oynandı", "kaçta", "hayır", "yanlış", "emin misin", "olmasın",
        "tekrar bak", "ya yarın", "devamı", "daha detaylı", "biraz daha", "o kişi", "o yer",
    )
    return any(k in m for k in ipuclari) or (len(m.split()) <= 4 and gecmis[-1].get("guncel", False))


def canli_arama_gerekli_mi(metin: str, gecmis: list[dict] | None = None) -> bool:
    if not metin:
        return False
    m = metin.lower()
    anahtarlar = (
        "hava", "derece", "sıcaklık", "yağmur", "kar ", "rüzgar", "nem ",
        "maç", "sonmaç", "skor", "kaç kaç", "puan", "lig", "fikstür", "derbi", "gol", "şampiyon",
        "dolar", "euro", "avro", "altın", "gram", "çeyrek", "kur", "borsa", "bitcoin", "kripto", "faiz",
        "haber", "gündem", "son dakika", "son durum", "bugün", "yarın", "dün", "bu hafta", "bu akşam",
        "kim kazandı", "ne zaman", "saat kaç", "fiyat", "deprem", "nöbetçi eczane",
        "namaz", "ezan", "iftar", "sahur", "güncel", "en son", "yeni çıktı", "kaç yaşında",
    )
    if any(k in m for k in anahtarlar):
        return True
    return bool(gecmis and gecmis[-1].get("guncel", False) and takip_sorusu_mu(metin, gecmis))


def arama_sorgusu_hazirla(transkript: str, gecmis: list[dict] | None = None) -> str:
    temiz = transkript.strip()
    if gecmis and takip_sorusu_mu(temiz, gecmis):
        ana_konu = gecmis[-1].get("konu") or gecmis[-1].get("soru", "")
        sorgu = ana_konu if any(w in temiz.lower() for w in ("hayır", "yanlış", "emin misin", "olmasın", "tekrar bak")) else f"{ana_konu} {temiz}"[:140]
    else:
        sorgu = temiz

    m = sorgu.lower()
    if any(w in m for w in ("bugün", "yarın", "dün", "hava", "derece", "sıcaklık", "namaz", "ezan", "nöbetçi")):
        return f"{sorgu} {tr_tarih_kisa()}"
    if any(w in m for w in ("maç", "sonmaç", "skor", "kaç kaç", "gol", "puan", "haber", "kur", "dolar", "altın")):
        return f"{sorgu} {tr_ay_yil()}"
    return sorgu


def tavily_web_ara_sync(sorgu: str, istek_id: str = "") -> str:
    if not TAVILY_API_KEY or not sorgu:
        return ""
    for zaman_araligi in ("week", None):
        try:
            body = {"api_key": TAVILY_API_KEY, "query": sorgu, "search_depth": "basic", "include_answer": True, "max_results": 4}
            if zaman_araligi:
                body["time_range"] = zaman_araligi
            req = urllib.request.Request(
                "https://api.tavily.com/search",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "SentioAssistant/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                if resp.status == 200:
                    veri = json.loads(resp.read().decode("utf-8"))
                    parcalar = []
                    ozet = str(veri.get("answer", "")).strip()
                    if ozet:
                        parcalar.append(f"Özet: {ozet[:280]}")
                    for r in (veri.get("results") or [])[:3]:
                        icerik = str(r.get("content", "")).strip()[:240]
                        if icerik:
                            parcalar.append(f"- {str(r.get('title', '')).strip()}: {icerik}")
                    if parcalar:
                        print(f"[{istek_id}][TAVILY] range={zaman_araligi} sorgu='{sorgu}'")
                        return "\n".join(parcalar)
        except Exception as e:
            print(f"[{istek_id}][TAVILY HATA] {e}")
    return ""


async def tavily_web_ara(sorgu: str, istek_id: str = "") -> str:
    return await asyncio.to_thread(tavily_web_ara_sync, sorgu, istek_id)


# ==================== KOMUT ALGILAYICI & PROFESYONEL AI MOTORU ====================
class SentioKomutYaniti(BaseModel):
    soru: str
    cevap: str
    komut: str


def hizli_komut_bul(metin: str) -> tuple[str, str] | None:
    if not metin or len(metin) > 85:
        return None
    m = metin.lower()
    if any(k in m for k in ("kapıya bak", "kapiya bak", "kapıda kim", "kapida kim", "fotoğraf çek", "fotograf cek", "foto çek", "kim gelmiş", "kim gelmis", "kamerayı aç", "kamerayi ac")):
        return "FOTO_CEK", "Hemen kapı kamerasından görüntü alıp ekrana yansıtıyorum."
    if any(k in m for k in ("uyku moduna", "ekranı uyut", "ekrani uyut", "uyumaya geç", "iyi geceler")):
        return "MOD_UYKU", "Uyku moduna geçiyorum, iyi geceler."
    if any(k in m for k in ("mutlu ol", "gülümse", "gulumse", "mutlu mod")):
        return "MOD_MUTLU", "Mutlu moda geçtim, keyfim yerinde."
    if any(k in m for k in ("normal moda", "normal yüz", "uyan sentio", "hazır ol", "hazir ol")):
        return "MOD_NORMAL", "Normal moda döndüm, dinlemeye hazırım."
    if any(k in m for k in ("zili çal", "zili cal", "zil test")):
        return "ZIL_CAL", "İç ünite kapı zilini test ediyorum."
    if any(k in m for k in ("acil durum", "yardım çağır", "yardim cagir")):
        return "ACIL_DURUM", "Acil durum yardım çağrısı başlatıldı!"
    if any(k in m for k in ("alarmı kapat", "alarmi kapat", "alarmı sustur", "uyarıyı kapat", "uyariyi kapat", "uyarıyı sustur", "ekranı sıfırla", "uyarıları sıfırla")):
        return "SIFIRLA", "Uyarılar sıfırlandı, normal moda dönüyorum."
    return None


def komut_etiketi_ayikla(metin: str) -> tuple[str, str]:
    ham = metin or ""
    eslesme = re.search(r"\[KOMUT\s*:\s*([A-Za-z_]+)\]", ham, flags=re.IGNORECASE)
    komut = "YOK"
    if eslesme:
        aday = eslesme.group(1).strip().upper()
        if aday in GECERLI_KOMUTLAR:
            komut = aday
        ham = re.sub(r"\[KOMUT\s*:\s*[A-Za-z_]+\]", "", ham, flags=re.IGNORECASE)
    return temiz_ses_metni(ham), komut


def komutu_uygula(komut: str):
    k = (komut or "YOK").strip().upper()
    if k == "FOTO_CEK":
        kamera_state["istek"] = True
        kamera_state["son_istek_ts"] = time.time()
        hareket_ekle("KOMUT", "Komutla kapı kamerasından fotoğraf istendi")
    elif k == "MOD_UYKU":
        durum_guncelle(tur="HAZIR", ifade="UYKU", metin="Uyku modu aktif")
        hareket_ekle("KOMUT", "Komutla UYKU moduna geçildi")
    elif k == "MOD_MUTLU":
        durum_guncelle(tur="HAZIR", ifade="MUTLU", metin="Mutlu mod aktif!")
        hareket_ekle("KOMUT", "Komutla MUTLU moda geçildi")
    elif k == "MOD_NORMAL":
        durum_guncelle(tur="HAZIR", ifade="NORMAL", metin=IDLE_METIN)
        hareket_ekle("KOMUT", "Komutla NORMAL moda dönüldü")
    elif k == "ZIL_CAL":
        durum_state["son_olay_zamani"] = tr_tam_zaman()
        durum_guncelle(tur="ZIL", ifade="MUTLU", metin=f"Kapıda biri var! ({tr_saat()})")
        hareket_ekle("KOMUT", "Komutla kapı zili uyarısı tetiklendi")
    elif k == "ACIL_DURUM":
        durum_state["son_olay_zamani"] = tr_tam_zaman()
        durum_guncelle(tur="ACIL", ifade="ACIL", metin=f"ACİL DURUM YARDIM ÇAĞRISI! ({tr_saat()})")
        hareket_ekle("KOMUT", "Komutla ACİL DURUM tetiklendi!")
    elif k == "SIFIRLA":
        durum_guncelle(tur="HAZIR", ifade="NORMAL", metin=IDLE_METIN)
        hareket_ekle("KOMUT", "Komutla uyarılar sıfırlandı")


def temiz_ses_metni(metin: str) -> str:
    t = re.sub(r"<think>.*?</think>", "", metin or "", flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", t)
    t = re.sub(r"[*_`#>~]+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    gorulen, temiz_liste = set(), []
    for c in re.split(r"(?<=[.!?])\s+", t):
        k = c.strip().lower()
        if not k or k in gorulen:
            continue
        gorulen.add(k)
        temiz_liste.append(c.strip())
        if len(temiz_liste) >= 3:
            break
    return " ".join(temiz_liste).strip()


_gemini_istemci = None


def gemini_istemcisi(yenile: bool = False):
    global _gemini_istemci
    if _gemini_istemci is None or yenile:
        _gemini_istemci = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(timeout=18000, api_version="v1beta"))
    return _gemini_istemci


def gemini_modellerini_kesfet(client, zorla: bool = False) -> list[str]:
    global ADAY_MODELLER, AKTIF_MODEL, _GEMINI_KESIF_ZAMANI
    simdi = time.time()
    if not zorla and _GEMINI_KESIF_ZAMANI > 0 and (simdi - _GEMINI_KESIF_ZAMANI) < 600:
        return ADAY_MODELLER
    try:
        yasak = ("embedding", "aqa", "imagen", "veo", "tts", "image", "audio", "robotics", "computer-use", "deep-research", "live", "learnlm")
        bulunan = []
        for m in client.models.list():
            ad = (getattr(m, "name", "") or "").removeprefix("models/")
            if not ad or ad in EMEKLI_MODELLER:
                continue
            actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if actions and not any("generateContent" in str(a) for a in actions):
                continue
            if "gemini" in ad.lower() and not any(y in ad.lower() for y in yasak):
                bulunan.append(ad)
        def oncelik(isim: str) -> tuple[int, str]:
            l = isim.lower()
            if "flash" in l and "lite" not in l and "preview" not in l: return (0, isim)
            if "flash" in l and "lite" not in l: return (1, isim)
            if "flash-lite" in l: return (2, isim)
            return (3, isim)
        bulunan.sort(key=oncelik)
        if bulunan:
            yeni_liste = [ENV_MODEL] if (ENV_MODEL and ENV_MODEL in bulunan) else []
            for item in bulunan:
                if item not in yeni_liste:
                    yeni_liste.append(item)
            ADAY_MODELLER = yeni_liste[:5]
            AKTIF_MODEL = ADAY_MODELLER[0]
            _GEMINI_KESIF_ZAMANI = simdi
            print(f"[GEMINI KESIF] Aktif modeller: {ADAY_MODELLER}")
    except Exception as e:
        print(f"[GEMINI KESIF HATA] {e}")
    return ADAY_MODELLER


def modelleri_sirala() -> list[str]:
    simdi = time.time()
    uygun = [m for m in ADAY_MODELLER if m not in EMEKLI_MODELLER and MODEL_COOLDOWN.get(m, 0.0) <= simdi]
    if AKTIF_MODEL in uygun:
        uygun.remove(AKTIF_MODEL)
        uygun.insert(0, AKTIF_MODEL)
    return uygun


def _model_icin_dusunme(model_adi: str):
    """Dusunme butcesini kontrollu acar; cevap dogrulugunu korurken token tasmasini onler."""
    if THINKING_SEVIYE in ("OFF", "NONE", "KAPALI"):
        if "2.5" in model_adi:
            try:
                return types.ThinkingConfig(thinking_budget=0)
            except Exception:
                return None
        return None

    if "2.5" in model_adi:
        butce = 512 if THINKING_SEVIYE in ("", "LOW", "DUSUK") else 1024
        try:
            return types.ThinkingConfig(thinking_budget=butce)
        except Exception:
            return None

    seviye = THINKING_SEVIYE if THINKING_SEVIYE in ("LOW", "MEDIUM", "HIGH") else "LOW"
    try:
        return types.ThinkingConfig(thinking_level=seviye)
    except Exception:
        try:
            return types.ThinkingConfig(thinking_budget=512)
        except Exception:
            return None


def _grounding_kullanildi_mi(yanit) -> bool:
    try:
        candidates = getattr(yanit, "candidates", None) or []
        gm = getattr(candidates[0], "grounding_metadata", None) if candidates else None
        return bool(gm and (getattr(gm, "web_search_queries", None) or getattr(gm, "grounding_chunks", None)))
    except Exception:
        return False


async def ai_yanit_uret(transkript: str, wav_bytes: bytes = b"", istek_id: str = "") -> tuple[str, str, str]:
    global AKTIF_MODEL
    if not GEMINI_API_KEY and not GROQ_API_KEY:
        return transkript, "Render ayarlarında API anahtarı tanımlı değil.", "YOK"

    if transkript:
        komut_sonuc = hizli_komut_bul(transkript)
        if komut_sonuc:
            return transkript, komut_sonuc[1], komut_sonuc[0]

    gecmis = hafiza_getir()
    takip = takip_sorusu_mu(transkript, gecmis)
    ana_konu = (gecmis[-1].get("konu") or gecmis[-1].get("soru", "")) if (takip and gecmis) else transkript
    guncel_soru = canli_arama_gerekli_mi(transkript, gecmis=gecmis)
    tavily_cache = {"baglam": ""}

    def _tavily_getir_sync() -> str:
        if not tavily_cache["baglam"] and transkript and TAVILY_API_KEY:
            tavily_cache["baglam"] = tavily_web_ara_sync(arama_sorgusu_hazirla(transkript, gecmis=gecmis), istek_id=istek_id)
        return tavily_cache["baglam"]

    sohbet_talimati = (
        f"Sen Sentio adında profesyonel, nazik ve zeki bir ev içi akıllı robot asistansın. "
        f"Güncel zaman: {tr_tarih_uzun()} (Türkiye saati). "
        "ANLAMA KURALLARI: Kullanıcının sözü ses tanımadan geldiği için ufak harf, telaffuz veya ek kaymaları olabilir; "
        "yazım hatasına takılma, bağlamdan asıl niyeti doğru kavrayıp doğrudan cevap ver. "
        "YANIT ÜSLUBU: Cevabın hoparlörden sesli okunacak. Doğal, akıcı ve kusursuz Türkçe konuşma dili kullan. "
        "'Bir yapay zekâ olarak', 'arama sonuçlarına göre' veya 'kaynaklarda' gibi robotik kalıplar kullanma; doğrudan bilgiyi ver. "
        "En fazla 2 kısa ve öz cümle (maksimum 45 kelime) yaz, cümleleri asla yarım bırakma. Madde işareti, markdown, emoji, parantez veya URL kullanma. "
        "TELAFUZ UYUMU: Kısaltma ve simge yerine okunuşa uygun yaz (ör. '22 derece', 'yüzde 60', 'Türk lirası', '2'ye 1'). "
        "Skorlarda ilk sayı ilk takıma, ikinci sayı ikinci takıma aittir; güncel veri yoksa uydurma, kısaca şu an erişemediğini söyle. "
        "CİHAZ KOMUTLARI: Kullanıcı doğal bir dille kapıya/kameraya bakmanı, uyku/mutlu/normal moda geçmeni, "
        "zili test etmeni, acil durum başlatmanı veya alarmı kapatmanı isterse cevabının en sonuna yalnızca uygun etiketi ekle: "
        "[KOMUT:FOTO_CEK], [KOMUT:MOD_UYKU], [KOMUT:MOD_MUTLU], [KOMUT:MOD_NORMAL], [KOMUT:ZIL_CAL], [KOMUT:ACIL_DURUM] veya [KOMUT:SIFIRLA]. "
        "Normal sorularda hiçbir komut etiketi ekleme. "
        f"Sadece cümle tamamen çözülemez ve anlamsızsa '{ANLASILMADI_MESAJI}' yaz."
    )
    ses_yedek_talimati = (
        f"{sohbet_talimati} soru alanına duyduğun cümleyi temiz Türkçe yaz. "
        "komut alanına FOTO_CEK, MOD_UYKU, MOD_MUTLU, MOD_NORMAL, ZIL_CAL, ACIL_DURUM, SIFIRLA veya YOK yaz."
    )

    async def _groq_yedek_dene() -> tuple[str, str, str]:
        if transkript and GROQ_API_KEY:
            baglam = tavily_cache["baglam"]
            if guncel_soru and not baglam and TAVILY_API_KEY:
                baglam = await tavily_web_ara(arama_sorgusu_hazirla(transkript, gecmis=gecmis), istek_id=istek_id)
                tavily_cache["baglam"] = baglam
            yedek_istek = f"Soru: {transkript}\n\nGüncel bilgi ({tr_tarih_kisa()}):\n{baglam}" if baglam else transkript
            ham_yanit, groq_err = await groq_metin_yanitla(yedek_istek, sohbet_talimati, gecmis=gecmis, istek_id=istek_id)
            if ham_yanit:
                temiz, komut = komut_etiketi_ayikla(ham_yanit)
                return temiz, komut, ""
            return "", "YOK", groq_err
        return "", "YOK", ""

    if not GEMINI_API_KEY:
        yedek, komut, groq_err = await _groq_yedek_dene()
        if yedek:
            hafizaya_ekle(transkript, yedek, guncel=guncel_soru, ana_konu=ana_konu)
            return transkript, yedek, komut
        if groq_err:
            hareket_ekle("HATA", f"[{istek_id}][GROQ] {groq_err[:160]}")
        return transkript, SUNUCU_GECIKTI_MESAJI, "YOK"

    def _istek_gonder() -> tuple[str, str, str]:
        global AKTIF_MODEL
        client = gemini_istemcisi()
        gemini_modellerini_kesfet(client, zorla=False)
        hatalar_ozet: list[str] = []
        sirali = modelleri_sirala()
        if not sirali:
            raise RuntimeError("Gemini modelleri gecici beklemede")

        for model_adi in sirali:
            thinking = _model_icin_dusunme(model_adi)
            araclar_aktif = True
            for deneme in range(2):
                try:
                    if transkript:
                        istek_metni, araclar = transkript, None
                        if guncel_soru:
                            if araclar_aktif:
                                araclar = [types.Tool(google_search=types.GoogleSearch())]
                            else:
                                baglam = _tavily_getir_sync()
                                if baglam:
                                    istek_metni = f"Soru: {transkript}\n\nGüncel bilgi ({tr_tarih_kisa()}):\n{baglam}"

                        icerikler = []
                        for h in gecmis:
                            icerikler.append(types.Content(role="user", parts=[types.Part.from_text(text=h["soru"])]))
                            icerikler.append(types.Content(role="model", parts=[types.Part.from_text(text=h["cevap"])]))
                        icerikler.append(types.Content(role="user", parts=[types.Part.from_text(text=istek_metni)]))

                        yanit = client.models.generate_content(
                            model=model_adi,
                            contents=icerikler,
                            config=types.GenerateContentConfig(
                                system_instruction=sohbet_talimati,
                                tools=araclar,
                                temperature=0.35,
                                max_output_tokens=2048,
                                thinking_config=thinking,
                            ),
                        )
                        if guncel_soru and araclar_aktif and not _grounding_kullanildi_mi(yanit):
                            if TAVILY_API_KEY and deneme == 0:
                                araclar_aktif = False
                                continue
                        AKTIF_MODEL = model_adi
                        cevap, komut = komut_etiketi_ayikla(yanit.text or "")
                        if cevap:
                            return transkript, cevap, komut
                    elif wav_bytes:
                        yanit = client.models.generate_content(
                            model=model_adi,
                            contents=[types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"), "Ses kaydındaki Türkçe soruyu yanıtla."],
                            config=types.GenerateContentConfig(
                                system_instruction=ses_yedek_talimati,
                                response_mime_type="application/json",
                                response_schema=SentioKomutYaniti,
                                temperature=0.3,
                                max_output_tokens=2048,
                                thinking_config=thinking,
                            ),
                        )
                        AKTIF_MODEL = model_adi
                        veri = json.loads((yanit.text or "").strip())
                        cevap, tag_komut = komut_etiketi_ayikla(str(veri.get("cevap", "")))
                        komut = str(veri.get("komut", "YOK")).strip().upper()
                        if komut not in GECERLI_KOMUTLAR:
                            komut = tag_komut
                        return temiz_ses_metni(str(veri.get("soru", ""))), cevap or ANLASILMADI_MESAJI, komut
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
                    if any(k in hata_kucuk for k in ("504", "503", "deadline", "timed out", "timeout", "unavailable")):
                        MODEL_COOLDOWN[model_adi] = time.time() + 120
                        client = gemini_istemcisi(yenile=True)
                        break
                    if deneme == 0:
                        if any(k in hata_kucuk for k in ("thinking", "budget", "level")):
                            thinking = None
                        else:
                            thinking, araclar_aktif = None, False
                        continue
                    break
        raise RuntimeError(" | ".join(hatalar_ozet[-2:]) or "Gemini yanit vermedi")

    try:
        t_gem = time.perf_counter()
        soru_out, cevap_out, komut_out = await asyncio.wait_for(asyncio.to_thread(_istek_gonder), timeout=22.0)
        durum_state["son_hata"] = ""
        print(f"[{istek_id}][GEMINI] model={AKTIF_MODEL} komut={komut_out} sure={time.perf_counter() - t_gem:.1f}s")
        hafizaya_ekle(soru_out or transkript, cevap_out, guncel=guncel_soru, ana_konu=ana_konu)
        return soru_out, cevap_out, komut_out
    except Exception as e:
        hata_metni = f"{type(e).__name__}: {e}"
        durum_state["son_hata"] = hata_metni[:220]
        print(f"[{istek_id}][GEMINI->GROQ] {hata_metni}")
        yedek_cevap, yedek_komut, groq_err = await _groq_yedek_dene()
        if yedek_cevap:
            hafizaya_ekle(transkript, yedek_cevap, guncel=guncel_soru, ana_konu=ana_konu)
            return transkript, yedek_cevap, yedek_komut
        hareket_ekle("HATA", f"[{istek_id}][AI] {hata_metni[:140]}")
        if groq_err:
            hareket_ekle("HATA", f"[{istek_id}][GROQ] {groq_err[:140]}")
        if "API_KEY_INVALID" in hata_metni or "API key not valid" in hata_metni:
            return transkript, "Gemini API anahtarı geçersiz görünüyor, kontrol et.", "YOK"
        return transkript, (SUNUCU_GECIKTI_MESAJI if transkript else ANLASILMADI_MESAJI), "YOK"


async def gemini_sesli_yanitla(temiz_wav: bytes, ham_wav: bytes = b"", istek_id: str = "") -> tuple[str, str, str]:
    t_stt = time.perf_counter()
    transkript, stt_ok = await sesi_metne_cevir(temiz_wav, ham_wav=ham_wav, istek_id=istek_id)
    print(f"[{istek_id}][STT] ok={stt_ok} transkript='{transkript}' sure={time.perf_counter() - t_stt:.1f}s")
    if stt_ok and not transkript:
        return "", ANLASILMADI_MESAJI, "YOK"
    return await ai_yanit_uret(transkript, wav_bytes=(temiz_wav or ham_wav), istek_id=istek_id)


# ==================== DIAGNOSTIK & KAYIT UC NOKTALARI ====================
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
                    config=types.GenerateContentConfig(max_output_tokens=1024, thinking_config=_model_icin_dusunme(m)),
                )
                return {"ok": True, "model": m, "sure_sn": round(time.perf_counter() - t0, 2), "cevap": (r.text or "").strip(), "kesfedilen_modeller": modeller, "denenen_hatalar": hatalar}
            except Exception as e:
                hatalar[m] = f"{type(e).__name__}: {str(e)[:160]}"
        return {"ok": False, "kesfedilen_modeller": modeller, "hatalar": hatalar}

    gem_sonuc = await asyncio.to_thread(_gemini_test)
    groq_modeller = await asyncio.to_thread(_groq_modellerini_getir, True)
    groq_cevap, groq_hata = await groq_metin_yanitla("Sadece 'Groq hazır' yaz.", "Kısa Türkçe yanıt ver.", istek_id="test")
    groq_sonuc = {"ok": bool(groq_cevap), "cevap": groq_cevap, "kesfedilen_modeller": groq_modeller, "hata": groq_hata}
    genel_ok = bool(gem_sonuc.get("ok") or groq_sonuc.get("ok"))
    return JSONResponse({"ok": genel_ok, "gemini": gem_sonuc, "groq": groq_sonuc}, status_code=200 if genel_ok else 502)


@app.get("/son-kayit-ham.wav")
async def son_kayit_ham_wav():
    wav = durum_state["son_kayit_ham_wav"]
    if not wav:
        return Response(status_code=404)
    return Response(content=wav, media_type="audio/wav", headers={"Cache-Control": "no-store", "Content-Disposition": 'inline; filename="sentio_ham_kayit.wav"', "Content-Length": str(len(wav))})


@app.get("/son-kayit-temiz.wav")
async def son_kayit_temiz_wav():
    wav = durum_state["son_kayit_temiz_wav"]
    if not wav:
        return Response(status_code=404)
    return Response(content=wav, media_type="audio/wav", headers={"Cache-Control": "no-store", "Content-Disposition": 'inline; filename="sentio_temiz_kayit.wav"', "Content-Length": str(len(wav))})


# ==================== ESP32 & KAMERA UC NOKTALARI ====================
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
        "foto_id": kamera_state["id"],
    }


@app.get("/tts-hizli")
async def tts_hizli(kod: str = "acilis", x_max_pcm: int = Header(default=VARSAYILAN_MAX_PCM)):
    kod_temiz = (kod or "acilis").strip().lower()
    metin = HIZLI_REPLI_METINLERI.get(kod_temiz)
    if not metin:
        return Response(status_code=404)

    hiz = hiz_degerini_sinirla(durum_state["tts_hiz"])
    anahtar = (kod_temiz, hiz)
    pcm = HIZLI_SES_CACHE.get(anahtar)
    if not pcm:
        pcm = await metni_pcm_yap(metin, max_pcm=x_max_pcm, istek_id=f"hizli-{kod_temiz}", hiz=hiz)
        if not pcm:
            return Response(status_code=503)
        HIZLI_SES_CACHE[anahtar] = pcm

    if x_max_pcm > 0 and len(pcm) > x_max_pcm:
        pcm = pcm[: (x_max_pcm & ~1)]

    sure_sn = (len(pcm) // 2) / float(TTS_SAMPLE_RATE)
    durum_state["esp_konusma_bitis"] = max(durum_state["esp_konusma_bitis"], time.time() + sure_sn + 1.0)

    return Response(
        content=pcm,
        media_type="application/octet-stream",
        headers={
            "x-sample-rate": str(TTS_SAMPLE_RATE),
            "X-Reply-Text": header_metin_kodla(metin),
            "Content-Length": str(len(pcm)),
        },
    )


@app.get("/ses-pcm")
async def ses_pcm_getir(x_max_pcm: int = Header(default=VARSAYILAN_MAX_PCM)):
    pcm = durum_state["bekleyen_pcm"]
    durum_state["bekleyen_pcm"] = b""
    durum_state["ses_var"] = False
    durum_state["esp_ses_kuyruk_zamani"] = 0.0
    if not pcm:
        return Response(status_code=204)
    if x_max_pcm > 0 and len(pcm) > x_max_pcm:
        pcm = pcm[: (x_max_pcm & ~1)]

    sure_sn = (len(pcm) // 2) / float(TTS_SAMPLE_RATE)
    durum_state["esp_konusma_bitis"] = max(durum_state["esp_konusma_bitis"], time.time() + sure_sn + 1.3)

    return Response(content=pcm, media_type="application/octet-stream", headers={"x-sample-rate": str(TTS_SAMPLE_RATE), "X-Reply-Text": header_metin_kodla(durum_state["metin"]), "Content-Length": str(len(pcm))})


@app.get("/son-yanit-ses")
async def son_yanit_ses_getir(x_max_pcm: int = Header(default=VARSAYILAN_MAX_PCM)):
    pcm = durum_state["son_yanit_pcm"]
    if not pcm:
        return Response(status_code=204)
    if x_max_pcm > 0 and len(pcm) > x_max_pcm:
        pcm = pcm[: (x_max_pcm & ~1)]

    sure_sn = (len(pcm) // 2) / float(TTS_SAMPLE_RATE)
    durum_state["esp_konusma_bitis"] = max(durum_state["esp_konusma_bitis"], time.time() + sure_sn + 1.3)

    return Response(content=pcm, media_type="application/octet-stream", headers={"x-sample-rate": str(TTS_SAMPLE_RATE), "X-Reply-Text": header_metin_kodla(durum_state["son_yanit_metin"]), "Content-Length": str(len(pcm))})


@app.post("/zil")
async def kapi_zili_bildir():
    simdi = time.time()
    if (simdi - durum_state["son_zil_ts"]) < 5.0:
        return {"ok": True, "tekrar": True, "tur": "ZIL", "saat": durum_state["son_olay_zamani"]}
    durum_state["son_zil_ts"] = simdi
    durum_state["son_olay_zamani"] = tr_tam_zaman()
    hareket_ekle("ZIL", "Kapı zili çaldı (Dış ünite)")
    durum_guncelle(tur="ZIL", ifade="MUTLU", metin=f"Kapıda misafir var! ({tr_saat()})")
    return {"ok": True, "tur": "ZIL", "saat": durum_state["son_olay_zamani"]}


@app.post("/acil")
async def acil_durum_bildir():
    simdi = time.time()
    if (simdi - durum_state["son_acil_ts"]) < 5.0:
        return {"ok": True, "tekrar": True, "tur": "ACIL", "saat": durum_state["son_olay_zamani"]}
    durum_state["son_acil_ts"] = simdi
    durum_state["son_olay_zamani"] = tr_tam_zaman()
    hareket_ekle("ACIL", "ACİL DURUM yardım çağrısı tetiklendi!")
    durum_guncelle(tur="ACIL", ifade="ACIL", metin=f"ACİL DURUM YARDIM ÇAĞRISI! ({tr_saat()})")
    return {"ok": True, "tur": "ACIL", "saat": durum_state["son_olay_zamani"]}


@app.post("/sesli-sor")
async def sesli_sor(request: Request, x_max_pcm: int = Header(default=VARSAYILAN_MAX_PCM), x_sample_rate: int = Header(default=16000)):
    t_bas = time.perf_counter()
    istek_id = uuid.uuid4().hex[:8]
    ham_pcm = await request.body()
    sr = x_sample_rate if 8000 <= x_sample_rate <= 48000 else 16000
    hiz = hiz_degerini_sinirla(durum_state["tts_hiz"])
    print(f"[{istek_id}][/sesli-sor] gelen_pcm_bayt={len(ham_pcm)} sr={sr} hiz={hiz}x")

    if len(ham_pcm) < 1600:
        cevap = "Ses çok kısa, tekrar konuş."
        yanit_pcm = await metni_pcm_yap(cevap, max_pcm=x_max_pcm, istek_id=istek_id, hiz=hiz)
        if yanit_pcm:
            return Response(content=yanit_pcm, media_type="application/octet-stream", headers={"x-sample-rate": str(TTS_SAMPLE_RATE), "X-Request-Id": istek_id, "X-Reply-Text": header_metin_kodla(cevap), "Content-Length": str(len(yanit_pcm))})
        return JSONResponse({"request_id": istek_id, "metin": cevap}, headers={"X-Request-Id": istek_id})

    yeni_soru_icin_temizle(istek_id)
    ham_duzgun = ham_pcm[: (len(ham_pcm) & ~1)]
    ham_wav = pcm_to_wav(ham_duzgun, sr)
    ham_sure = (len(ham_duzgun) // 2) / float(sr)

    temiz_pcm, rms = await asyncio.to_thread(pcm_on_isle, ham_duzgun, sr)
    durum_state["son_kayit_ham_wav"] = ham_wav
    durum_state["son_kayit_saat"] = tr_tam_zaman()
    durum_state["son_kayit_bilgi"] = f"{ham_sure:.1f} sn | {sr} Hz | RMS: {rms:.0f} | {len(ham_duzgun) // 1024} KB"

    if not temiz_pcm:
        durum_state["son_kayit_temiz_wav"] = b""
        soru, cevap, komut = "", ANLASILMADI_MESAJI, "YOK"
    else:
        wav_veri = pcm_to_wav(temiz_pcm, sr)
        durum_state["son_kayit_temiz_wav"] = wav_veri
        soru, cevap, komut = await gemini_sesli_yanitla(wav_veri, ham_wav=ham_wav, istek_id=istek_id)

    cevap = cevabi_sigdir(cevap, x_max_pcm, hiz=hiz)
    limit_pcm = (x_max_pcm if x_max_pcm and x_max_pcm > 0 else VARSAYILAN_MAX_PCM) & ~1

    yanit_pcm = await metni_pcm_yap(cevap, max_pcm=0, istek_id=istek_id, hiz=hiz)
    for _ in range(2):
        if not yanit_pcm or len(yanit_pcm) <= limit_pcm:
            break
        kisa = kisalt_cumle(cevap, max(45, int(len(cevap) * (limit_pcm / float(len(yanit_pcm))) * 0.90)))
        if kisa == cevap:
            break
        cevap = kisa
        yanit_pcm = await metni_pcm_yap(cevap, max_pcm=0, istek_id=istek_id, hiz=hiz)
    if yanit_pcm and len(yanit_pcm) > limit_pcm:
        yanit_pcm = yanit_pcm[:limit_pcm]

    guncel = durum_state["aktif_istek_id"] == istek_id
    if guncel:
        if soru:
            durum_state["son_soru"] = soru
            durum_state["son_cevap"] = cevap
            durum_state["son_cevap_zamani"] = time.time()
            hareket_ekle("SORU", f"[{istek_id}] {soru}")
        if komut and komut != "YOK":
            komutu_uygula(komut)
            hareket_ekle("AI", f"[{istek_id}][{komut}] {cevap}")
        else:
            hareket_ekle("AI", f"[{istek_id}] {cevap}")
            durum_state["tur"], durum_state["ifade"], durum_state["metin"] = "HAZIR", "NORMAL", IDLE_METIN

    if yanit_pcm:
        if guncel:
            durum_state["son_yanit_id"] += 1
            durum_state["son_yanit_pcm"] = yanit_pcm
            durum_state["son_yanit_metin"] = cevap
            sure_sn = (len(yanit_pcm) // 2) / float(TTS_SAMPLE_RATE)
            durum_state["esp_konusma_bitis"] = max(durum_state["esp_konusma_bitis"], time.time() + sure_sn + 1.3)
        print(f"[{istek_id}][/sesli-sor] yanit_id={durum_state['son_yanit_id']} pcm={len(yanit_pcm)} sure={time.perf_counter() - t_bas:.1f}s")
        return Response(
            content=yanit_pcm,
            media_type="application/octet-stream",
            headers={"x-sample-rate": str(TTS_SAMPLE_RATE), "X-Request-Id": istek_id, "X-Reply-Id": str(durum_state["son_yanit_id"]), "X-Reply-Text": header_metin_kodla(cevap), "Content-Length": str(len(yanit_pcm))},
        )
    return JSONResponse({"request_id": istek_id, "soru": soru, "metin": cevap}, headers={"X-Request-Id": istek_id})


@app.post("/kamera-yukle")
async def kamera_yukle(request: Request):
    veri = await request.body()
    if not veri:
        return {"ok": False, "hata": "Boş görüntü"}

    simdi = time.time()
    manuel_taze = kamera_state["son_istek_ts"] > kamera_state["son_yukleme_ts"]
    if not manuel_taze and (simdi - kamera_state["son_yukleme_ts"]) < 5.0:
        print("[KAMERA] 5 sn icindeki tekrar yukleme engellendi")
        return {"ok": True, "tekrar": True, "id": kamera_state["id"], "saat": kamera_state["saat"]}

    kamera_state["id"] += 1
    kamera_state["jpeg"] = veri
    kamera_state["saat"] = tr_tam_zaman()
    kamera_state["son_yukleme_ts"] = simdi
    kamera_state["istek"] = False
    hareket_ekle("KAMERA", f"Kapı kamerası fotoğraf çekti ({len(veri) // 1024} KB)")
    return {"ok": True, "id": kamera_state["id"], "boyut": len(veri), "saat": kamera_state["saat"]}


@app.get("/son-fotograf")
async def son_fotograf():
    if not kamera_state["jpeg"]:
        return Response(status_code=404)
    return Response(content=kamera_state["jpeg"], media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/kamera-istek")
async def kamera_istek_olustur():
    kamera_state["istek"] = True
    kamera_state["son_istek_ts"] = time.time()
    hareket_ekle("PANEL", "Web panelinden anlık fotoğraf istendi")
    return {"ok": True, "istek": True}


@app.get("/kamera-istek")
async def kamera_istek_durum():
    istek_var = bool(kamera_state["istek"])
    if istek_var:
        kamera_state["istek"] = False
    return {"istek": istek_var, "son_saat": kamera_state["saat"]}


# ==================== WEB KONTROL PANELI UC NOKTALARI ====================
@app.post("/panel-sifirla")
async def panel_sifirla():
    durum_guncelle(tur="HAZIR", ifade="NORMAL", metin=IDLE_METIN)
    return {"ok": True}


@app.post("/panel-hiz")
async def panel_hiz_ayarla(request: Request):
    hiz = hiz_degerini_sinirla((await request.json()).get("hiz", 1.0))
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
    metin = str(veri.get("metin", "")).strip() or IDLE_METIN
    hiz = hiz_degerini_sinirla(veri.get("hiz", durum_state["tts_hiz"]))
    pcm = await metni_pcm_yap(metin, max_pcm=VARSAYILAN_MAX_PCM, hiz=hiz) if (bool(veri.get("seslendir", False)) and metin) else b""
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
    hareket_ekle("DUYURU", f'Ev içi duyuru ({hiz:g}x): "{metin}"')
    durum_guncelle(tur="HAZIR", ifade="MUTLU", metin=metin, ses_pcm=pcm)
    return {"ok": True, "ses_bayt": len(pcm), "hiz": hiz}


@app.post("/panel-sesli-duyuru")
async def panel_sesli_duyuru(
    request: Request,
    mod: str = "direkt",
    hiz: float | None = None,
    x_sample_rate: int = Header(default=16000),
):
    istek_id = uuid.uuid4().hex[:8]
    ham_pcm = await request.body()
    sr = x_sample_rate if 8000 <= x_sample_rate <= 48000 else 16000
    aktif_hiz = hiz_degerini_sinirla(durum_state["tts_hiz"] if hiz is None else hiz)
    durum_state["tts_hiz"] = aktif_hiz

    temiz_pcm, rms = await asyncio.to_thread(tarayici_pcm_hazirla, ham_pcm)
    if not temiz_pcm:
        return JSONResponse({"ok": False, "hata": "Ses çok kısık veya boş geldi, tekrar dene."}, status_code=400)

    if mod == "direkt":
        sinir = VARSAYILAN_MAX_PCM & ~1
        if len(temiz_pcm) > sinir:
            temiz_pcm = temiz_pcm[:sinir]
        sure = (len(temiz_pcm) // 2) / float(sr)
        hareket_ekle("DUYURU", f"Ev içi canlı sesli duyuru (İnterkom, {sure:.1f} sn)")
        durum_guncelle(tur="HAZIR", ifade="MUTLU", metin="Ev Ici Sesli Duyuru", ses_pcm=temiz_pcm)
        return {"ok": True, "mod": "direkt", "mesaj": f"Sesin evdeki robot hoparlörüne gönderildi ({sure:.1f} sn).", "ses_bayt": len(temiz_pcm)}

    wav_veri = pcm_to_wav(temiz_pcm, sr)
    metin, _ = await sesi_metne_cevir(wav_veri, ham_wav=wav_veri, istek_id=istek_id)
    if not metin:
        return JSONResponse({"ok": False, "hata": "Konuşma anlaşılamadı, tekrar söyle."}, status_code=400)

    pcm = await metni_pcm_yap(metin, max_pcm=VARSAYILAN_MAX_PCM, istek_id=istek_id, hiz=aktif_hiz)
    hareket_ekle("DUYURU", f'Ev içi mikrofon duyurusu ({aktif_hiz:g}x): "{metin}"')
    durum_guncelle(tur="HAZIR", ifade="MUTLU", metin=metin, ses_pcm=pcm)
    return {"ok": True, "mod": "tts", "metin": metin, "mesaj": f'Sentio evde duyurdu: "{metin}"', "ses_bayt": len(pcm)}


@app.post("/panel-yazili-sor")
async def panel_yazili_sor(request: Request):
    veri = await request.json()
    soru = str(veri.get("soru", "")).strip()
    if not soru:
        return JSONResponse({"ok": False, "hata": "Boş soru"}, status_code=400)
    seslendir = bool(veri.get("seslendir", True))
    tarayici_cal = bool(veri.get("tarayici_cal", False))
    hiz = hiz_degerini_sinirla(veri.get("hiz", durum_state["tts_hiz"]))
    durum_state["tts_hiz"] = hiz
    istek_id = uuid.uuid4().hex[:8]
    yeni_soru_icin_temizle(istek_id)

    soru_sonuc, cevap, komut = await ai_yanit_uret(soru, wav_bytes=b"", istek_id=istek_id)
    cevap = cevabi_sigdir(cevap, VARSAYILAN_MAX_PCM, hiz=hiz)
    pcm = await metni_pcm_yap(cevap, max_pcm=VARSAYILAN_MAX_PCM, istek_id=istek_id, hiz=hiz) if ((seslendir or tarayici_cal) and cevap) else b""

    durum_state["son_soru"] = soru_sonuc or soru
    durum_state["son_cevap"] = cevap
    durum_state["son_cevap_zamani"] = time.time()
    hareket_ekle("SORU", f"[{istek_id}][YAZILI] {soru}")

    if komut and komut != "YOK":
        komutu_uygula(komut)
        hareket_ekle("AI", f"[{istek_id}][{komut}] {cevap}")
        if seslendir and pcm:
            durum_guncelle(metin=cevap, ses_pcm=pcm)
    else:
        hareket_ekle("AI", f"[{istek_id}] {cevap}")
        durum_guncelle(tur="HAZIR", ifade="MUTLU", metin=cevap, ses_pcm=(pcm if seslendir else None))

    audio_b64 = base64.b64encode(pcm_to_wav(pcm, TTS_SAMPLE_RATE)).decode("ascii") if (tarayici_cal and pcm) else ""
    return {"ok": True, "request_id": istek_id, "soru": soru, "cevap": cevap, "komut": komut, "hiz": hiz, "ses_bayt": len(pcm), "audio_b64": audio_b64}


@app.post("/panel-sesli-sor")
async def panel_sesli_sor(
    request: Request,
    esp_seslendir: bool = False,
    canli: bool = False,
    hiz: float | None = None,
    x_sample_rate: int = Header(default=16000),
):
    istek_id = uuid.uuid4().hex[:8]
    ham_pcm = await request.body()
    sr = x_sample_rate if 8000 <= x_sample_rate <= 48000 else 16000
    aktif_hiz = hiz_degerini_sinirla(durum_state["tts_hiz"] if hiz is None else hiz)
    durum_state["tts_hiz"] = aktif_hiz

    if canli:
        mesgul, _ = esp_mesgul_bilgi()
        if mesgul:
            return {"ok": True, "sessiz": True, "yanki": True, "soru": "", "cevap": "", "audio_b64": "", "esp_tahmini_sn": 0.0}

    temiz_pcm, rms = await asyncio.to_thread(tarayici_pcm_hazirla, ham_pcm)
    if not temiz_pcm:
        if canli:
            return {"ok": True, "sessiz": True, "soru": "", "cevap": "", "audio_b64": "", "esp_tahmini_sn": 0.0}
        return JSONResponse({"ok": False, "hata": "Mikrofon sesi duyulamadı, tekrar dene."}, status_code=400)

    wav_veri = pcm_to_wav(temiz_pcm, sr)
    transkript, stt_ok = await sesi_metne_cevir(wav_veri, ham_wav=wav_veri, istek_id=istek_id)
    if not transkript:
        if canli:
            return {"ok": True, "sessiz": True, "soru": "", "cevap": "", "audio_b64": "", "esp_tahmini_sn": 0.0}
        return {"ok": True, "sessiz": False, "soru": "", "cevap": ANLASILMADI_MESAJI, "komut": "YOK", "audio_b64": "", "esp_tahmini_sn": 0.0}

    if canli and kendi_sesi_mi(transkript):
        print(f"[{istek_id}][LIVE-YANKI ELENDI] '{transkript}'")
        return {"ok": True, "sessiz": True, "yanki": True, "soru": "", "cevap": "", "audio_b64": "", "esp_tahmini_sn": 0.0}

    yeni_soru_icin_temizle(istek_id)
    soru_out, cevap, komut = await ai_yanit_uret(transkript, wav_bytes=wav_veri, istek_id=istek_id)
    cevap = cevabi_sigdir(cevap, VARSAYILAN_MAX_PCM, hiz=aktif_hiz)
    pcm = await metni_pcm_yap(cevap, max_pcm=VARSAYILAN_MAX_PCM, istek_id=istek_id, hiz=aktif_hiz) if cevap else b""

    etiket = "LIVE" if canli else "WEB-MIC"
    durum_state["son_soru"] = soru_out or transkript
    durum_state["son_cevap"] = cevap
    durum_state["son_cevap_zamani"] = time.time()
    hareket_ekle("SORU", f"[{istek_id}][{etiket}] {durum_state['son_soru']}")

    if komut and komut != "YOK":
        komutu_uygula(komut)
        hareket_ekle("AI", f"[{istek_id}][{komut}] {cevap}")
        if esp_seslendir and pcm:
            durum_guncelle(metin=cevap, ses_pcm=pcm)
    else:
        hareket_ekle("AI", f"[{istek_id}] {cevap}")
        if esp_seslendir and pcm:
            durum_guncelle(tur="HAZIR", ifade="MUTLU", metin=cevap, ses_pcm=pcm)

    esp_tahmini_sn = round((len(pcm) // 2) / float(TTS_SAMPLE_RATE), 1) if (esp_seslendir and pcm) else 0.0
    audio_b64 = base64.b64encode(pcm_to_wav(pcm, TTS_SAMPLE_RATE)).decode("ascii") if pcm else ""
    return {
        "ok": True,
        "sessiz": False,
        "request_id": istek_id,
        "soru": durum_state["son_soru"],
        "cevap": cevap,
        "komut": komut,
        "hiz": aktif_hiz,
        "audio_b64": audio_b64,
        "esp_tahmini_sn": esp_tahmini_sn,
    }


@app.post("/panel-hareket-temizle")
async def panel_hareket_temizle():
    durum_state["hareketler"].clear()
    durum_state["sohbet_gecmisi"].clear()
    for k in ("son_soru", "son_cevap", "son_esp_metin", "son_hata", "son_kayit_saat", "son_kayit_bilgi"):
        durum_state[k] = ""
    durum_state["son_cevap_zamani"] = 0.0
    durum_state["esp_ses_kuyruk_zamani"] = 0.0
    durum_state["esp_konusma_bitis"] = 0.0
    durum_state["son_kayit_ham_wav"] = b""
    durum_state["son_kayit_temiz_wav"] = b""
    return {"ok": True}


@app.get("/panel-durum")
async def panel_durum():
    esp_mesgul, esp_kalan = esp_mesgul_bilgi()
    return {
        "saat": tr_tam_zaman(),
        "tur": durum_state["tur"],
        "ifade": durum_state["ifade"],
        "metin": durum_state["metin"],
        "tts_hiz": durum_state["tts_hiz"],
        "hafiza_tur": len(hafiza_getir()),
        "esp_konusuyor": esp_mesgul,
        "esp_kalan_sn": esp_kalan,
        "olay_saat": durum_state["son_olay_zamani"],
        "son_soru": durum_state["son_soru"],
        "son_cevap": durum_state["son_cevap"],
        "son_hata": durum_state["son_hata"],
        "foto_id": kamera_state["id"],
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
  :root{--bg:#0b0f17;--card:#131926;--card-2:#192132;--border:#263044;--text:#e6edf7;--muted:#8b98b0;--cyan:#06b6d4;--green:#10b981;--amber:#f59e0b;--red:#ef4444;}
  *{box-sizing:border-box;}
  body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--text);margin:0;padding:16px;}
  .container{max-width:1100px;margin:0 auto;}
  .topbar{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;background:var(--card);border:1px solid var(--border);border-radius:14px;padding:14px 18px;margin-bottom:16px;}
  .brand{display:flex;align-items:center;gap:10px;}
  .brand-dot{width:12px;height:12px;border-radius:50%;background:var(--cyan);box-shadow:0 0 12px var(--cyan);}
  .brand h1{font-size:18px;margin:0;letter-spacing:.3px;}
  .status-group{display:flex;align-items:center;gap:8px;flex-wrap:wrap;}
  .pill{padding:5px 10px;border-radius:999px;font-size:11px;font-weight:700;background:var(--card-2);border:1px solid var(--border);color:var(--muted);}
  .pill.HAZIR{background:rgba(16,185,129,.15);color:#34d399;border-color:rgba(16,185,129,.4);}
  .pill.ZIL{background:rgba(245,158,11,.18);color:#fbbf24;border-color:rgba(245,158,11,.5);}
  .pill.ACIL{background:rgba(239,68,68,.2);color:#f87171;border-color:rgba(239,68,68,.5);}
  .pill.ai-ok{color:#38bdf8;border-color:rgba(56,189,248,.35);}
  .pill.ai-warn{color:#fbbf24;border-color:rgba(251,191,36,.35);}
  .pill.ai-err{color:#f87171;border-color:rgba(248,113,113,.45);}
  .grid{display:grid;grid-template-columns:1.18fr .82fr;gap:16px;}
  @media(max-width:860px){.grid{grid-template-columns:1fr;}}
  .card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:16px;margin-bottom:16px;}
  .card-head{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;flex-wrap:wrap;}
  .card-head h2{font-size:15px;margin:0;color:#f1f5f9;}
  .sub{font-size:12px;color:var(--muted);}

  .cam-box{position:relative;background:#070a10;border:1px solid var(--border);border-radius:10px;overflow:hidden;height:300px;display:flex;align-items:center;justify-content:center;user-select:none;touch-action:none;cursor:grab;}
  .cam-box.dragging{cursor:grabbing;}
  .cam-box img{max-width:100%;max-height:100%;object-fit:contain;display:block;transform-origin:center center;transition:transform 60ms ease-out;pointer-events:none;user-select:none;-webkit-user-drag:none;}
  .cam-box.dragging img{transition:none;}
  .cam-empty{position:absolute;color:var(--muted);font-size:13px;text-align:center;padding:20px;pointer-events:none;}
  .cam-toolbar{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-top:10px;background:#0b0f17;border:1px solid var(--border);border-radius:10px;padding:7px 10px;}
  .zoom-controls{display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
  .zoom-val{min-width:44px;text-align:center;font-size:12px;font-weight:700;color:#67e8f9;}
  .cam-hint{font-size:11px;color:var(--muted);}

  .modal-bg{position:fixed;inset:0;background:rgba(5,8,15,.95);z-index:9999;display:none;flex-direction:column;}
  .modal-bg.open{display:flex;}
  .modal-top{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;padding:12px 18px;background:#111827;border-bottom:1px solid var(--border);}
  .modal-stage{flex:1;position:relative;overflow:hidden;display:flex;align-items:center;justify-content:center;touch-action:none;user-select:none;cursor:grab;}
  .modal-stage.dragging{cursor:grabbing;}
  .modal-stage img{max-width:94vw;max-height:84vh;object-fit:contain;transform-origin:center center;transition:transform 60ms ease-out;pointer-events:none;user-select:none;-webkit-user-drag:none;}
  .modal-stage.dragging img{transition:none;}
  input[type="range"].zoom-slider{width:120px;accent-color:var(--cyan);cursor:pointer;}

  .btn-row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;}
  button{background:var(--card-2);color:var(--text);border:1px solid var(--border);padding:9px 13px;border-radius:9px;font-size:13px;font-weight:600;cursor:pointer;transition:.15s ease;}
  button:hover{border-color:var(--cyan);background:#1e293b;}
  button:disabled{opacity:.55;cursor:not-allowed;}
  button.active-mode{border-color:var(--cyan);background:rgba(6,182,212,.18);color:#67e8f9;}
  button.primary{background:#0284c7;border-color:#0369a1;color:#fff;}
  button.primary:hover{background:#0369a1;}
  button.success{background:#059669;border-color:#047857;color:#fff;}
  button.success:hover{background:#047857;}
  button.danger{background:rgba(239,68,68,.16);border-color:rgba(239,68,68,.45);color:#fca5a5;}
  button.danger:hover{background:rgba(239,68,68,.28);}
  button.rec-on{background:#dc2626;border-color:#ef4444;color:#fff;animation:pulse 1.2s infinite;}
  button.live-on{background:#059669;border-color:#34d399;color:#fff;box-shadow:0 0 14px rgba(16,185,129,.45);}
  button.sm{padding:6px 10px;font-size:12px;}
  @keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,.55);}50%{box-shadow:0 0 0 7px rgba(239,68,68,0);}}
  .speed-bar{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;background:#0b0f17;border:1px solid var(--border);border-radius:10px;padding:8px 10px;margin-bottom:12px;}
  .speed-label{font-size:12px;color:var(--muted);font-weight:600;}
  .speed-btns{display:flex;flex-wrap:wrap;gap:5px;}
  .speed-btn{padding:5px 8px;font-size:11px;border-radius:7px;}
  .input-group{display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap;}
  input[type="text"],input:not([type]){flex:1;min-width:190px;background:#0b0f17;border:1px solid var(--border);border-radius:9px;padding:10px 12px;color:var(--text);font-size:13px;}
  input:focus{outline:none;border-color:var(--cyan);}
  .check-row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;margin:8px 0 10px;font-size:12px;color:var(--muted);}
  .check-row label{display:flex;align-items:center;gap:6px;cursor:pointer;color:#cbd5e1;}
  .voice-panel{background:#0b0f17;border:1px solid var(--border);border-radius:11px;padding:12px;margin-bottom:12px;}
  .vu-wrap{height:7px;background:#1e293b;border-radius:999px;overflow:hidden;margin-top:9px;}
  .vu-bar{height:100%;width:0%;background:linear-gradient(90deg,#10b981,#06b6d4,#f59e0b);transition:width 60ms linear;}
  .status-line{font-size:12px;color:#38bdf8;margin-top:8px;min-height:16px;line-height:1.4;}
  .active-msg{background:var(--card-2);border-left:3px solid var(--cyan);padding:10px 12px;border-radius:8px;font-size:13px;margin-bottom:12px;color:#dbeafe;}
  .audio-item{background:var(--card-2);border:1px solid var(--border);border-radius:10px;padding:10px 12px;margin-bottom:10px;}
  .audio-item:last-child{margin-bottom:0;}
  .audio-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:12px;font-weight:600;color:#cbd5e1;}
  .audio-head a{color:#38bdf8;text-decoration:none;font-size:11px;}
  audio{width:100%;height:36px;display:block;}
  .qa-box{background:var(--card-2);border:1px solid var(--border);border-radius:10px;padding:11px 12px;margin-bottom:12px;font-size:13px;}
  .qa-q{color:#fcd34d;font-weight:600;margin-bottom:6px;}
  .qa-a{color:#e0f2fe;line-height:1.45;}
  .log-list{list-style:none;padding:0;margin:0;max-height:460px;overflow-y:auto;}
  .log-item{display:flex;align-items:flex-start;gap:10px;padding:10px 0;border-bottom:1px solid var(--border);font-size:13px;}
  .log-item:last-child{border-bottom:none;}
  .tag{font-size:10px;font-weight:700;padding:3px 7px;border-radius:6px;min-width:62px;text-align:center;background:#1e293b;color:#94a3b8;}
  .tag.SORU{background:rgba(251,191,36,.18);color:#fcd34d;}
  .tag.ZIL{background:rgba(245,158,11,.2);color:#fbbf24;}
  .tag.ACIL{background:rgba(239,68,68,.2);color:#f87171;}
  .tag.HATA{background:rgba(239,68,68,.25);color:#fca5a5;}
  .tag.AI{background:rgba(6,182,212,.2);color:#22d3ee;}
  .tag.KOMUT{background:rgba(168,85,247,.22);color:#c084fc;}
  .tag.KAMERA{background:rgba(59,130,246,.2);color:#60a5fa;}
  .tag.DUYURU{background:rgba(16,185,129,.2);color:#34d399;}
  .log-body{flex:1;line-height:1.4;}
  .log-time{font-size:11px;color:var(--muted);margin-top:2px;}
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
      <!-- 1. KAPI KAMERASI -->
      <div class="card">
        <div class="card-head">
          <div>
            <h2>Canlı Kapı Kamerası</h2>
            <div class="sub" id="fotoSaat">Henüz görüntü alınmadı</div>
          </div>
          <div class="btn-row">
            <button class="primary sm" onclick="fotoIste()">Anlık Fotoğraf Çek</button>
            <button class="sm" type="button" onclick="modalAc()">⛶ Tam Ekran</button>
            <a id="fotoIndir" href="/son-fotograf" download="sentio_kapi_foto.jpg" style="text-decoration:none"><button class="sm" type="button">İndir</button></a>
          </div>
        </div>
        <div class="cam-box" id="camBox">
          <div class="cam-empty" id="camEmpty">Zile basıldığında veya fotoğraf istendiğinde görüntü hem burada hem iç ünite ekranında görünür.</div>
          <img id="kamImg" src="/son-fotograf"
               onload="this.style.display='block';document.getElementById('camEmpty').style.display='none';"
               onerror="this.style.display='none';document.getElementById('camEmpty').style.display='block';" />
        </div>
        <div class="cam-toolbar">
          <div class="zoom-controls">
            <button class="sm" type="button" onclick="inlineViewer.step(-0.5)">− Küçült</button>
            <span id="inlineZoomVal" class="zoom-val">100%</span>
            <button class="sm" type="button" onclick="inlineViewer.step(0.5)">+ Yakınlaştır</button>
            <button class="sm" type="button" onclick="inlineViewer.reset()">Sıfırla</button>
          </div>
          <span class="cam-hint">Tekerlek / çift tık: Yakınlaştır • Sürükle: Kaydır</span>
        </div>
      </div>

      <!-- 2. EV ICI SESLI DUYURU -->
      <div class="card">
        <div class="card-head">
          <div>
            <h2>Ev İçi Sesli Duyuru (Yazılı &amp; Mikrofon)</h2>
            <div class="sub">Evdeki robotun hoparlöründen içeridekilere yazılı veya mikrofonla anlık duyuru gönder</div>
          </div>
          <button class="sm" type="button" onclick="hizliMesaj('Sentio iç ünite ses sistemi aktif ve hazır.')">Hoparlör Testi</button>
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

        <div class="input-group">
          <input id="msgInput" placeholder="Örn: Yoldayım, 10 dakikaya evde olurum..." onkeydown="if(event.key==='Enter') mesajGonder()" />
          <button class="success" id="btnSeslendir" type="button" onclick="mesajGonder()">Evde Seslendir</button>
        </div>

        <div class="voice-panel">
          <div class="btn-row" style="justify-content:space-between;">
            <button id="btnDuyuruMic" class="primary" type="button" onclick="duyuruMikrofonTetikle()">🎙️ Mikrofonla Evde Duyur</button>
            <label style="font-size:12px;color:#cbd5e1;display:flex;align-items:center;gap:6px;cursor:pointer;">
              <input id="duyuruDirektChk" type="checkbox" checked />
              Kendi sesimle çal (İnterkom — kapalıysa Sentio seslendirir)
            </label>
          </div>
          <div class="vu-wrap"><div id="vuDuyuru" class="vu-bar"></div></div>
          <div id="duyuruDurum" class="status-line"></div>
        </div>

        <div class="btn-row">
          <button class="sm" type="button" onclick="hizliMesaj('Kapıda biri var, müsait olan kapıya bakabilir mi?')">Kapıya bakın</button>
          <button class="sm" type="button" onclick="hizliMesaj('Yoldayım, birazdan evde olurum.')">Eve geliyorum</button>
          <button class="sm" type="button" onclick="hizliMesaj('Müsait olduğunda beni telefonla arayabilir misin?')">Beni ara</button>
          <button class="sm" type="button" onclick="hizliMesaj('Her şey yolunda mı, bir şeye ihtiyacınız var mı?')">İyi misiniz?</button>
        </div>
      </div>

      <!-- 3. SENTIO AI ASISTAN -->
      <div class="card">
        <div class="card-head">
          <div>
            <h2>Sentio AI Asistan (Yazılı / Sesli / Canlı LIVE)</h2>
            <div class="sub">ESP32 yankı korumalı canlı sohbet ve tek tuşla sesli soru</div>
          </div>
          <div class="btn-row">
            <span class="sub" id="hafizaBilgi">Hafıza: 0 tur</span>
            <button class="sm" type="button" onclick="hafizaTemizle()">Hafızayı Sıfırla</button>
          </div>
        </div>

        <div class="voice-panel">
          <div class="btn-row">
            <button id="btnAiMic" class="primary" type="button" onclick="aiMikrofonTetikle()">🎙️ Sesli Sor (Tek Soru)</button>
            <button id="btnAiLive" class="success" type="button" onclick="liveSohbetTetikle()">🟢 Canlı Sohbet Başlat (LIVE)</button>
          </div>
          <div class="check-row" style="margin-bottom:4px;">
            <label><input id="aiTarayiciChk" type="checkbox" checked onchange="sesCikisDengele('pc')" /> Cevabı buradan (PC/Tel) çal</label>
            <label><input id="aiEspChk" type="checkbox" onchange="sesCikisDengele('esp')" /> İç üniteden (ESP32) seslendir</label>
          </div>
          <div class="vu-wrap"><div id="vuAi" class="vu-bar"></div></div>
          <div id="aiDurum" class="status-line">Hazır — Profesyonel Türkçe seslendirme ve ESP32 yankı kilidi aktif.</div>
        </div>

        <div class="input-group">
          <input id="aiInput" placeholder="Sentio'ya yazılı soru veya komut yaz..." onkeydown="if(event.key==='Enter') aiYaziliSor()" />
          <button class="primary" id="btnAiSor" type="button" onclick="aiYaziliSor()">Yazılı Sor</button>
        </div>

        <div class="btn-row">
          <button class="sm" type="button" onclick="hizliAiSor('Bugün Gaziantep hava durumu nasıl?')">Hava durumu</button>
          <button class="sm" type="button" onclick="hizliAiSor('Saat kaç?')">Saat kaç</button>
          <button class="sm" type="button" onclick="hizliAiSor('Kapıya bak')">Kapıya bak</button>
        </div>
      </div>

      <!-- 4. ROBOT YUZU KONTROLU -->
      <div class="card">
        <div class="card-head">
          <h2>Sentio Robot Yüzü &amp; Durum Kontrolü</h2>
          <button class="sm" onclick="sifirla()">Uyarıyı Sıfırla</button>
        </div>
        <div class="active-msg" id="durumMetin">Sistem durumu yükleniyor...</div>
        <div class="btn-row">
          <button id="btnNormal" class="sm" onclick="modAyarla('HAZIR','NORMAL','Konuşmak için ekrana dokun',false)">Normal Yüz</button>
          <button id="btnMutlu" class="sm" onclick="modAyarla('HAZIR','MUTLU','Merhaba, her şey yolunda!',true)">Mutlu Yüz</button>
          <button id="btnUyku" class="sm" onclick="modAyarla('HAZIR','UYKU','Uyku modu aktif',false)">Uyku Modu</button>
          <button id="btnAcil" class="sm danger" onclick="modAyarla('ACIL','ACIL','ACİL DURUM YARDIM ÇAĞRISI!',false)">Acil Durum Ekranı</button>
        </div>
      </div>
    </div>

    <div>
      <div class="card">
        <div class="card-head">
          <div>
            <h2>Son ESP32 Mikrofon Kaydı</h2>
            <div class="sub" id="kayitBilgi">Henüz ses kaydı gelmedi</div>
          </div>
        </div>
        <div id="kayitBos" class="sub">Ekrandan KONUŞ tuşuyla konuşup bitirdiğinde ses kaydın otomatik burada görünür.</div>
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
              <span>2. STT Kaydı (Ham Geçiş)</span>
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
            <div class="sub">Sorulan sorular, LIVE sohbet, duyuru ve kamera kayıtları</div>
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

<!-- TAM EKRAN FOTOGRAF INCELEME MODALI -->
<div id="fotoModal" class="modal-bg">
  <div class="modal-top">
    <div>
      <strong style="font-size:14px;">Kapı Kamerası — Tam Ekran İnceleme</strong>
      <div class="sub" id="modalSaat">Görüntü bekleniyor</div>
    </div>
    <div class="zoom-controls">
      <button class="sm" type="button" onclick="modalViewer.step(-0.5)">−</button>
      <input id="modalZoomSlider" class="zoom-slider" type="range" min="1" max="6" step="0.1" value="1" oninput="modalViewer.setScale(parseFloat(this.value))" />
      <span id="modalZoomVal" class="zoom-val">100%</span>
      <button class="sm" type="button" onclick="modalViewer.step(0.5)">+</button>
      <button class="sm" type="button" onclick="modalViewer.reset()">Sıfırla</button>
      <a id="modalIndir" href="/son-fotograf" download="sentio_kapi_foto.jpg" style="text-decoration:none"><button class="sm primary" type="button">İndir</button></a>
      <button class="sm danger" type="button" onclick="modalKapat()">✕ Kapat</button>
    </div>
  </div>
  <div id="modalStage" class="modal-stage">
    <img id="modalImg" src="/son-fotograf" alt="Kapı Kamerası" />
  </div>
</div>

<script>
let sonFotoId=0,sonKayitSaat="",aktifHiz=1.0,hizYuklendi=false,yenileniyor=false;
const escHtml=s=>String(s||"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");

function createZoomViewer(boxEl,imgEl,valEl,sliderEl){
  let scale=1,tx=0,ty=0,dragging=false,sx=0,sy=0,pinchDist=0,pinchScale=1;
  const clamp=(v,mn,mx)=>Math.max(mn,Math.min(mx,v));

  function apply(){
    if(scale<=1.01){scale=1;tx=0;ty=0;}
    const maxPanX=(boxEl.clientWidth*(scale-1))/2+60;
    const maxPanY=(boxEl.clientHeight*(scale-1))/2+60;
    tx=clamp(tx,-maxPanX,maxPanX);
    ty=clamp(ty,-maxPanY,maxPanY);
    imgEl.style.transform=`translate(${tx}px,${ty}px) scale(${scale.toFixed(3)})`;
    if(valEl) valEl.textContent=Math.round(scale*100)+'%';
    if(sliderEl) sliderEl.value=scale.toFixed(1);
  }
  function setScale(s){scale=clamp(s,1,6);apply();}
  function step(d){setScale(scale+d);}
  function reset(){scale=1;tx=0;ty=0;apply();}

  boxEl.addEventListener('wheel',e=>{e.preventDefault();step(e.deltaY<0?0.35:-0.35);},{passive:false});
  boxEl.addEventListener('dblclick',()=>{if(scale>1.2) reset(); else setScale(2.5);});
  boxEl.addEventListener('pointerdown',e=>{
    if(scale<=1||e.pointerType==='touch') return;
    dragging=true;sx=e.clientX-tx;sy=e.clientY-ty;
    boxEl.classList.add('dragging');
    try{boxEl.setPointerCapture(e.pointerId);}catch(_){}
  });
  boxEl.addEventListener('pointermove',e=>{if(!dragging) return;tx=e.clientX-sx;ty=e.clientY-sy;apply();});
  const stopDrag=()=>{dragging=false;boxEl.classList.remove('dragging');};
  boxEl.addEventListener('pointerup',stopDrag);
  boxEl.addEventListener('pointercancel',stopDrag);

  boxEl.addEventListener('touchstart',e=>{
    if(e.touches.length===2){
      pinchDist=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);
      pinchScale=scale;dragging=false;
    }else if(e.touches.length===1&&scale>1){
      dragging=true;sx=e.touches[0].clientX-tx;sy=e.touches[0].clientY-ty;
      boxEl.classList.add('dragging');
    }
  },{passive:true});
  boxEl.addEventListener('touchmove',e=>{
    if(e.touches.length===2&&pinchDist>0){
      e.preventDefault();
      const d=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);
      setScale(pinchScale*(d/pinchDist));
    }else if(e.touches.length===1&&dragging){
      e.preventDefault();
      tx=e.touches[0].clientX-sx;ty=e.touches[0].clientY-sy;apply();
    }
  },{passive:false});
  boxEl.addEventListener('touchend',()=>{pinchDist=0;stopDrag();});

  return {setScale,step,reset};
}

const inlineViewer=createZoomViewer(document.getElementById('camBox'),document.getElementById('kamImg'),document.getElementById('inlineZoomVal'),null);
const modalViewer=createZoomViewer(document.getElementById('modalStage'),document.getElementById('modalImg'),document.getElementById('modalZoomVal'),document.getElementById('modalZoomSlider'));

function modalAc(){
  const m=document.getElementById('fotoModal');
  document.getElementById('modalImg').src=document.getElementById('kamImg').src;
  document.getElementById('modalSaat').textContent=document.getElementById('fotoSaat').textContent;
  modalViewer.reset();
  m.classList.add('open');
}
function modalKapat(){document.getElementById('fotoModal').classList.remove('open');}
document.addEventListener('keydown',e=>{if(e.key==='Escape') modalKapat();});

let micCtx=null,micStream=null,micSrc=null,micProc=null,micGain=null;
let aktifKayitTip=null,kayitParcalari=[],onTampon=[],kayitBasMs=0;
let liveDurum="kapali",espHariciSustur=false,konusmaBasladi=false,esikSayac=0,sonSesMs=0;
let aktifAudio=null;

function sesCikisDengele(secilen){
  const pcChk=document.getElementById('aiTarayiciChk');
  const espChk=document.getElementById('aiEspChk');
  if(aktifKayitTip==='live'){
    if(secilen==='esp'&&espChk.checked) pcChk.checked=false;
    if(secilen==='pc'&&pcChk.checked) espChk.checked=false;
  }
}

function downsampleTo16k(floatBuf,inRate){
  if(inRate===16000){
    const out=new Int16Array(floatBuf.length);
    for(let i=0;i<floatBuf.length;i++){const s=Math.max(-1,Math.min(1,floatBuf[i]));out[i]=s<0?s*32768:s*32767;}
    return out;
  }
  const ratio=inRate/16000,newLen=Math.round(floatBuf.length/ratio),out=new Int16Array(newLen);
  for(let i=0;i<newLen;i++){
    const pos=i*ratio,idx=Math.floor(pos),frac=pos-idx;
    const s0=floatBuf[idx]||0,s1=(idx+1<floatBuf.length)?floatBuf[idx+1]:s0;
    const s=Math.max(-1,Math.min(1,s0+(s1-s0)*frac));
    out[i]=s<0?s*32768:s*32767;
  }
  return out;
}

function birlestirInt16(list){
  let total=0;for(const a of list) total+=a.length;
  const res=new Int16Array(total);let off=0;
  for(const a of list){res.set(a,off);off+=a.length;}
  return res;
}

function sesCaldur(){
  if(aktifAudio){try{aktifAudio.pause();aktifAudio.src="";}catch(e){}aktifAudio=null;}
}

function wavBase64Cal(b64){
  return new Promise(resolve=>{
    sesCaldur();
    if(!b64){resolve();return;}
    const a=new Audio("data:audio/wav;base64,"+b64);
    aktifAudio=a;
    a.onended=()=>{if(aktifAudio===a) aktifAudio=null;resolve();};
    a.onerror=()=>{if(aktifAudio===a) aktifAudio=null;resolve();};
    a.play().catch(()=>{if(aktifAudio===a) aktifAudio=null;resolve();});
  });
}

async function espBitmesiniBekle(tahminiSn){
  const t0=Date.now();
  const maxBekleMs=Math.min(26000,Math.max(8500,Math.round(((tahminiSn||3)+7.0)*1000)));
  await new Promise(r=>setTimeout(r,650));
  while(aktifKayitTip==='live'&&(Date.now()-t0)<maxBekleMs){
    try{
      const st=await (await fetch('/panel-durum')).json();
      if(!st.esp_konusuyor) break;
      const kalan=st.esp_kalan_sn?(' (~'+st.esp_kalan_sn+' sn)'):'';
      document.getElementById('aiDurum').textContent='🔇 LIVE: İç ünite (ESP32) konuşuyor, mikrofon susturuldu'+kalan+'...';
    }catch(e){break;}
    await new Promise(r=>setTimeout(r,450));
  }
  if(aktifKayitTip==='live') await new Promise(r=>setTimeout(r,500));
}

async function mikrofonKapat(){
  aktifKayitTip=null;liveDurum="kapali";espHariciSustur=false;konusmaBasladi=false;esikSayac=0;
  kayitParcalari=[];onTampon=[];
  if(micProc){try{micProc.disconnect();}catch(e){}micProc=null;}
  if(micSrc){try{micSrc.disconnect();}catch(e){}micSrc=null;}
  if(micGain){try{micGain.disconnect();}catch(e){}micGain=null;}
  if(micStream){micStream.getTracks().forEach(t=>t.stop());micStream=null;}
  if(micCtx){try{await micCtx.close();}catch(e){}micCtx=null;}
  document.getElementById('vuDuyuru').style.width='0%';
  document.getElementById('vuAi').style.width='0%';
  const bD=document.getElementById('btnDuyuruMic');bD.textContent='🎙️ Mikrofonla Evde Duyur';bD.className='primary';
  const bA=document.getElementById('btnAiMic');bA.textContent='🎙️ Sesli Sor (Tek Soru)';bA.className='primary';
  const bL=document.getElementById('btnAiLive');bL.textContent='🟢 Canlı Sohbet Başlat (LIVE)';bL.className='success';
}

async function mikrofonAc(tip){
  if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia){
    throw new Error("Tarayıcı mikrofon API'sini desteklemiyor (HTTPS gerekli).");
  }
  micStream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true,channelCount:1}});
  const AC=window.AudioContext||window.webkitAudioContext;
  micCtx=new AC();
  if(micCtx.state==='suspended') await micCtx.resume();
  micSrc=micCtx.createMediaStreamSource(micStream);
  micProc=micCtx.createScriptProcessor(4096,1,1);
  micGain=micCtx.createGain();micGain.gain.value=0;

  aktifKayitTip=tip;
  kayitParcalari=[];onTampon=[];kayitBasMs=Date.now();
  konusmaBasladi=false;esikSayac=0;sonSesMs=Date.now();

  micProc.onaudioprocess=e=>{
    if(!aktifKayitTip) return;
    const inp=e.inputBuffer.getChannelData(0);
    let sumSq=0;for(let i=0;i<inp.length;i++) sumSq+=inp[i]*inp[i];
    const rms=Math.sqrt(sumSq/inp.length);
    const pct=Math.min(100,Math.round(rms*420))+'%';

    if(aktifKayitTip==='duyuru'){
      document.getElementById('vuDuyuru').style.width=pct;
      kayitParcalari.push(downsampleTo16k(inp,micCtx.sampleRate));
      if(Date.now()-kayitBasMs>=15000) duyuruMikrofonTetikle();
    }else if(aktifKayitTip==='ai'){
      document.getElementById('vuAi').style.width=pct;
      kayitParcalari.push(downsampleTo16k(inp,micCtx.sampleRate));
      if(Date.now()-kayitBasMs>=15000) aiMikrofonTetikle();
    }else if(aktifKayitTip==='live'){
      if(liveDurum!=='dinliyor'||espHariciSustur){
        document.getElementById('vuAi').style.width='0%';
        kayitParcalari=[];onTampon=[];konusmaBasladi=false;esikSayac=0;
        return;
      }
      document.getElementById('vuAi').style.width=pct;
      const chunk=downsampleTo16k(inp,micCtx.sampleRate);
      if(!konusmaBasladi){
        onTampon.push(chunk);if(onTampon.length>5) onTampon.shift();
        if(rms>0.028){
          esikSayac++;
          if(esikSayac>=2){
            konusmaBasladi=true;esikSayac=0;
            kayitBasMs=Date.now();sonSesMs=Date.now();
            kayitParcalari=onTampon.slice();onTampon=[];
            document.getElementById('aiDurum').textContent='🟢 LIVE: Konuşma algılandı, dinliyorum...';
          }
        }else{esikSayac=0;}
      }else{
        kayitParcalari.push(chunk);
        if(rms>0.020) sonSesMs=Date.now();
        const sessizMs=Date.now()-sonSesMs;
        const toplamMs=Date.now()-kayitBasMs;
        if(sessizMs>1150||toplamMs>13000){
          const gonderilecek=birlestirInt16(kayitParcalari);
          kayitParcalari=[];konusmaBasladi=false;esikSayac=0;
          if(gonderilecek.length>=7500){liveTurGonder(gonderilecek);}
          else{document.getElementById('aiDurum').textContent='🟢 LIVE: Dinliyorum... Konuşabilirsin.';}
        }
      }
    }
  };

  micSrc.connect(micProc);micProc.connect(micGain);micGain.connect(micCtx.destination);
}

async function duyuruMikrofonTetikle(){
  const durum=document.getElementById('duyuruDurum');
  if(aktifKayitTip==='duyuru'){
    const pcm=birlestirInt16(kayitParcalari);
    await mikrofonKapat();
    if(pcm.length<3200){durum.textContent='Kayıt çok kısa, tekrar dene.';return;}
    const mod=document.getElementById('duyuruDirektChk').checked?'direkt':'tts';
    durum.textContent=mod==='direkt'?'Sesin evdeki robot hoparlörüne gönderiliyor...':'Konuşman metne çevrilip evde seslendiriliyor...';
    try{
      const r=await fetch(`/panel-sesli-duyuru?mod=${mod}&hiz=${aktifHiz}`,{
        method:'POST',
        headers:{'Content-Type':'application/octet-stream','x-sample-rate':'16000'},
        body:pcm.buffer
      });
      const d=await r.json();
      durum.textContent=d.ok?(d.mesaj||'Duyuru gönderildi.'):('Hata: '+(d.hata||'Gönderilemedi'));
      yenile();
    }catch(e){durum.textContent='Bağlantı hatası oluştu.';}
    return;
  }
  sesCaldur();await mikrofonKapat();
  try{
    await mikrofonAc('duyuru');
    const b=document.getElementById('btnDuyuruMic');
    b.textContent='⏹️ Kaydı Bitir & Duyur';b.className='rec-on';
    durum.textContent='🔴 Kayıt açık — konuş, bitince tekrar tıkla...';
  }catch(e){durum.textContent='Mikrofon açılamadı: '+e.message;}
}

async function aiMikrofonTetikle(){
  const durum=document.getElementById('aiDurum');
  if(aktifKayitTip==='ai'){
    const pcm=birlestirInt16(kayitParcalari);
    await mikrofonKapat();
    if(pcm.length<3200){durum.textContent='Kayıt çok kısa, tekrar dene.';return;}
    const esp=document.getElementById('aiEspChk').checked?'true':'false';
    const tarayici=document.getElementById('aiTarayiciChk').checked;
    durum.textContent='Sentio dinledi, düşünüyor...';
    try{
      const r=await fetch(`/panel-sesli-sor?esp_seslendir=${esp}&canli=false&hiz=${aktifHiz}`,{
        method:'POST',
        headers:{'Content-Type':'application/octet-stream','x-sample-rate':'16000'},
        body:pcm.buffer
      });
      const d=await r.json();
      if(d.ok){
        durum.textContent=(d.soru?('Sen: "'+d.soru+'" → '):'')+'Sentio: '+(d.cevap||'');
        yenile();
        if(tarayici&&d.audio_b64) await wavBase64Cal(d.audio_b64);
      }else durum.textContent='Hata: '+(d.hata||'Yanıt alınamadı');
    }catch(e){durum.textContent='Bağlantı hatası oluştu.';}
    return;
  }
  sesCaldur();await mikrofonKapat();
  try{
    await mikrofonAc('ai');
    const b=document.getElementById('btnAiMic');
    b.textContent='⏹️ Bitir & Sor';b.className='rec-on';
    durum.textContent='🔴 Dinliyorum — sorunu söyle, bitince tekrar tıkla...';
  }catch(e){durum.textContent='Mikrofon açılamadı: '+e.message;}
}

async function liveSohbetTetikle(){
  const durum=document.getElementById('aiDurum');
  if(aktifKayitTip==='live'){
    sesCaldur();await mikrofonKapat();
    durum.textContent='Canlı sohbet durduruldu.';
    return;
  }
  sesCaldur();await mikrofonKapat();
  try{
    await mikrofonAc('live');
    liveDurum='dinliyor';
    const b=document.getElementById('btnAiLive');
    b.textContent='⏹️ Canlı Sohbeti Durdur';b.className='live-on';
    const espAcik=document.getElementById('aiEspChk').checked;
    durum.textContent=espAcik
      ? '🟢 LIVE AKTİF (ESP32 Çıkışı): Konuş, ESP32 konuşurken mikrofon otomatik susacak.'
      : '🟢 LIVE AKTİF (PC/Tel Çıkışı): Dinliyorum... Normal sesle konuşabilirsin.';
  }catch(e){durum.textContent='Canlı sohbet için mikrofon açılamadı: '+e.message;}
}

async function liveTurGonder(pcm){
  if(aktifKayitTip!=='live') return;
  liveDurum='dusunuyor';
  const durum=document.getElementById('aiDurum');
  durum.textContent='🟣 LIVE: Sentio düşünüyor...';
  const espAcik=document.getElementById('aiEspChk').checked;
  const tarayici=document.getElementById('aiTarayiciChk').checked;
  try{
    const r=await fetch(`/panel-sesli-sor?esp_seslendir=${espAcik?'true':'false'}&canli=true&hiz=${aktifHiz}`,{
      method:'POST',
      headers:{'Content-Type':'application/octet-stream','x-sample-rate':'16000'},
      body:pcm.buffer
    });
    const d=await r.json();
    if(aktifKayitTip!=='live') return;
    if(d.ok&&!d.sessiz&&d.cevap){
      durum.textContent='🔊 LIVE — Sen: "'+d.soru+'" → Sentio: '+d.cevap;
      yenile();
      if(tarayici&&d.audio_b64){
        liveDurum='konusuyor';
        await wavBase64Cal(d.audio_b64);
        await new Promise(res=>setTimeout(res,350));
      }
      if(espAcik&&aktifKayitTip==='live'){
        liveDurum='esp_bekliyor';
        durum.textContent='🔇 LIVE: İç ünite (ESP32) konuşuyor, mikrofon susturuldu...';
        await espBitmesiniBekle(d.esp_tahmini_sn||3);
      }
    }
  }catch(e){
    if(aktifKayitTip==='live') durum.textContent='⚠️ LIVE bağlantı gecikti, tekrar dinliyorum...';
  }
  if(aktifKayitTip==='live'){
    kayitParcalari=[];onTampon=[];konusmaBasladi=false;esikSayac=0;
    liveDurum='dinliyor';
    durum.textContent='🟢 LIVE: Dinliyorum... Konuşabilirsin.';
  }
}

function hizButonlariniGuncelle(hiz){
  aktifHiz=Number(hiz)||1.0;
  document.querySelectorAll('#hizButonlari .speed-btn').forEach(b=>{
    b.classList.toggle('active-mode',Math.abs(Number(b.getAttribute('data-hiz'))-aktifHiz)<0.01);
  });
}

async function hizSec(hiz){
  hizButonlariniGuncelle(hiz);
  try{await fetch('/panel-hiz',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({hiz:aktifHiz})});}catch(e){}
}

async function hafizaTemizle(){
  await fetch('/panel-hafiza-temizle',{method:'POST'});
  document.getElementById('aiDurum').textContent='Sohbet hafızası sıfırlandı.';
  yenile();
}

async function yenile(){
  if(yenileniyor||document.hidden) return;
  yenileniyor=true;
  try{
    const d=await (await fetch('/panel-durum')).json();
    if(!hizYuklendi&&d.tts_hiz){hizButonlariniGuncelle(d.tts_hiz);hizYuklendi=true;}

    if(aktifKayitTip==='live'&&liveDurum==='dinliyor'){
      const onceki=espHariciSustur;
      espHariciSustur=Boolean(d.esp_konusuyor);
      if(espHariciSustur&&!onceki){
        document.getElementById('aiDurum').textContent='🔇 LIVE: İç ünite konuşuyor, mikrofon geçici susturuldu...';
      }else if(!espHariciSustur&&onceki){
        document.getElementById('aiDurum').textContent='🟢 LIVE: Dinliyorum... Konuşabilirsin.';
      }
    }

    const badge=document.getElementById('durumBadge');
    badge.textContent=d.tur+' ('+d.ifade+')';badge.className='pill '+d.tur;

    const aiBadge=document.getElementById('aiBadge');
    aiBadge.textContent=d.api_hazir?('Gemini: '+d.model):'Gemini Anahtarı Yok!';
    aiBadge.className='pill '+(d.api_hazir?'ai-ok':'ai-err');

    const groqBadge=document.getElementById('groqBadge');
    groqBadge.textContent=d.groq_hazir?'Groq STT: Aktif':'Groq STT: Yedek Mod';
    groqBadge.className='pill '+(d.groq_hazir?'ai-ok':'ai-warn');

    const tavilyBadge=document.getElementById('tavilyBadge');
    tavilyBadge.textContent=d.tavily_hazir?'Web: Google + Tavily':'Web: Google Arama';
    tavilyBadge.className='pill ai-ok';

    document.getElementById('saatBilgi').textContent='Sunucu Saati: '+d.saat;
    document.getElementById('durumMetin').textContent='Aktif Ekran Mesajı: '+d.metin;
    document.getElementById('hafizaBilgi').textContent='Hafıza: '+(d.hafiza_tur||0)+' tur';

    const kayitBos=document.getElementById('kayitBos'),kayitKutu=document.getElementById('kayitKutu'),temizKutu=document.getElementById('temizKutu');
    if(d.kayit_var){
      kayitBos.style.display='none';kayitKutu.style.display='block';
      document.getElementById('kayitBilgi').textContent=(d.kayit_saat||'')+' — '+(d.kayit_bilgi||'');
      temizKutu.style.display=d.temiz_kayit_var?'block':'none';
      if(d.kayit_saat&&d.kayit_saat!==sonKayitSaat){
        sonKayitSaat=d.kayit_saat;const ts=Date.now();
        const hamEl=document.getElementById('hamAudio');hamEl.src='/son-kayit-ham.wav?t='+ts;hamEl.load();
        document.getElementById('hamIndir').href='/son-kayit-ham.wav?t='+ts;
        if(d.temiz_kayit_var){
          const temizEl=document.getElementById('temizAudio');temizEl.src='/son-kayit-temiz.wav?t='+ts;temizEl.load();
          document.getElementById('temizIndir').href='/son-kayit-temiz.wav?t='+ts;
        }
      }
    }else{
      sonKayitSaat="";kayitBos.style.display='block';kayitKutu.style.display='none';
      document.getElementById('kayitBilgi').textContent='Henüz ses kaydı gelmedi';
    }

    const qaBox=document.getElementById('sonSohbetBox');
    if(d.son_soru){
      qaBox.style.display='block';
      document.getElementById('sonSoruMetin').textContent='Soru: '+d.son_soru;
      document.getElementById('sonCevapMetin').textContent='Sentio: '+(d.son_cevap||'');
    }else qaBox.style.display='none';

    document.getElementById('btnNormal').classList.toggle('active-mode',d.tur==='HAZIR'&&d.ifade==='NORMAL');
    document.getElementById('btnMutlu').classList.toggle('active-mode',d.tur==='HAZIR'&&d.ifade==='MUTLU');
    document.getElementById('btnUyku').classList.toggle('active-mode',d.tur==='HAZIR'&&d.ifade==='UYKU');

    const ul=document.getElementById('hareketListe');
    ul.innerHTML=(d.hareketler&&d.hareketler.length>0)
      ? d.hareketler.map(h=>`<li class="log-item"><span class="tag ${escHtml(h.tur)}">${escHtml(h.tur)}</span><div class="log-body"><div>${escHtml(h.aciklama)}</div><div class="log-time">${escHtml(h.zaman)}</div></div></li>`).join('')
      : '<li class="log-item"><span class="sub">Henüz hareket kaydı bulunmuyor.</span></li>';

    if(d.foto_var&&d.foto_id!==sonFotoId){
      sonFotoId=d.foto_id;
      const yeniUrl='/son-fotograf?t='+Date.now();
      document.getElementById('fotoSaat').textContent='Son Çekim: '+d.foto_saat;
      document.getElementById('kamImg').src=yeniUrl;
      document.getElementById('fotoIndir').href=yeniUrl;
      document.getElementById('modalIndir').href=yeniUrl;
      inlineViewer.reset();
      if(document.getElementById('fotoModal').classList.contains('open')){
        document.getElementById('modalImg').src=yeniUrl;
        document.getElementById('modalSaat').textContent='Son Çekim: '+d.foto_saat;
        modalViewer.reset();
      }
    }
  }catch(e){}finally{yenileniyor=false;}
}

async function fotoIste(){
  await fetch('/kamera-istek',{method:'POST'});
  document.getElementById('fotoSaat').textContent='Kameraya çekim komutu gönderildi, bekleniyor...';
  yenile();
}
async function sifirla(){await fetch('/panel-sifirla',{method:'POST'});yenile();}
async function modAyarla(tur,ifade,metin,seslendir){
  document.getElementById('durumMetin').textContent='Uygulanıyor: '+metin;
  await fetch('/panel-ifade',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({tur,ifade,metin,seslendir,hiz:aktifHiz})});
  yenile();
}
async function mesajGonder(){
  const inp=document.getElementById('msgInput'),metin=inp.value.trim();
  if(!metin) return;
  const btn=document.getElementById('btnSeslendir');btn.disabled=true;
  try{
    await fetch('/panel-mesaj',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({metin,hiz:aktifHiz})});
    inp.value='';document.getElementById('duyuruDurum').textContent='Evde duyuruldu: "'+metin+'"';yenile();
  }finally{btn.disabled=false;}
}
async function hizliMesaj(metin){
  await fetch('/panel-mesaj',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({metin,hiz:aktifHiz})});
  document.getElementById('duyuruDurum').textContent='Evde duyuruldu: "'+metin+'"';yenile();
}
async function aiYaziliSor(){
  const inp=document.getElementById('aiInput'),soru=inp.value.trim();
  if(!soru) return;
  const btn=document.getElementById('btnAiSor'),durum=document.getElementById('aiDurum');
  const esp=document.getElementById('aiEspChk').checked;
  const tarayici=document.getElementById('aiTarayiciChk').checked;
  btn.disabled=true;durum.textContent='Sentio düşünüyor...';
  try{
    const d=await (await fetch('/panel-yazili-sor',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({soru,seslendir:esp,tarayici_cal:tarayici,hiz:aktifHiz})})).json();
    if(d.ok){
      inp.value='';durum.textContent='Sentio ('+d.hiz+'x): '+(d.cevap||'');yenile();
      if(tarayici&&d.audio_b64) await wavBase64Cal(d.audio_b64);
    }else durum.textContent='Hata: '+(d.hata||'Yanıt alınamadı');
  }catch(e){durum.textContent='Bağlantı hatası oluştu.';}
  finally{btn.disabled=false;}
}
function hizliAiSor(soru){document.getElementById('aiInput').value=soru;aiYaziliSor();}
async function hareketTemizle(){await fetch('/panel-hareket-temizle',{method:'POST'});yenile();}

setInterval(yenile,1500);
document.addEventListener('visibilitychange',()=>{if(!document.hidden) yenile();});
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
