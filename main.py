import subprocess
import tempfile
import edge_tts
from fastapi import Response

HIZLI_REPLI_METINLERI = {
    "acilis": "Merhaba! Akıllı ev robotu Sentio hizmetinizde.",
    "goz":    "Ayy! Gözüme geldi!",
    "sev":    "Çok teşekkürler, harikasın!",
    "gidik":  "Haha, gıdıklanıyorum!",
    "uyku":   "Ben biraz dinleniyorum, ihtiyacın olursa ekrana dokun.",
    "uyan":   "Tekrar buradayım, seni dinliyorum!",
    "sistem": "Sistem aktif, her şey yolunda.",
}
HIZLI_SES_CACHE: dict[str, bytes] = {}


async def _hizli_metni_pcm_yap(metin: str, ses: str = "tr-TR-AhmetNeural", hiz: str = "+6%") -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        mp3_yol = f.name
    try:
        comm = edge_tts.Communicate(metin, voice=ses, rate=hiz)
        await comm.save(mp3_yol)
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", mp3_yol, "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return proc.stdout
    finally:
        try:
            os.remove(mp3_yol)
        except OSError:
            pass


@app.get("/tts-hizli")
async def tts_hizli(kod: str = "acilis"):
    kod = (kod or "acilis").strip().lower()
    metin = HIZLI_REPLI_METINLERI.get(kod)
    if not metin:
        return Response(status_code=404)

    pcm = HIZLI_SES_CACHE.get(kod)
    if not pcm:
        pcm = await _hizli_metni_pcm_yap(metin)
        HIZLI_SES_CACHE[kod] = pcm

    return Response(content=pcm, media_type="application/octet-stream")
