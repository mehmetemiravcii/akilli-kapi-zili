import os
import io
import json
import base64
import asyncio
import datetime
from typing import List, Dict
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from google import genai
from google.genai import types
from tavily import TavilyClient
import edge_tts

# ==================== API ANAHTARLARI ====================
GEMINI_API_KEY = "AQ.Ab8RN6K1Z7j2R3DOBHxrP55iIvnocPRYDwOd8rnb403duVUB1w"
TAVILY_API_KEY = "tvly-3Q9q77-TURdhbkCLrX11a9ZLCAf28z5AY00Uovc9WjlkI7iDd"
# =========================================================

app = FastAPI(title="Akilli Kapi Zili AI Merkezi")

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

# Son 5 konusma turu hafizasi
konusma_gecmisi: List[Dict[str, str]] = []

KULLANICI_PROFILI = (
    "Kullanicinin adi Mehmet Emir Avci, 2006 dogumlu, Gaziantep Universitesi Teknik Bilimler MYO "
    "Robotik ve Yapay Zeka bolumu ogrencisi, Gaziantep/Turkiye'de yasiyor. "
    "Kullaniciya samimi sekilde 'Kral' diye hitap et. "
    "Cevaplarin net, dogru, dogal ve sesli okunmaya uygun akici Turkce cumleler olsun; "
    "markdown isaretleri (*, #, -) veya emoji kullanma. Maksimum 2-3 kisa cumle kur."
)

def guncel_tarih_saat() -> str:
    simdi = datetime.datetime.now()
    aylar = [
        "Ocak", "Subat", "Mart", "Nisan", "Mayis", "Haziran",
        "Temmuz", "Agustos", "Eylul", "Ekim", "Kasim", "Aralik"
    ]
    sezon_bas = simdi.year if simdi.month >= 7 else simdi.year - 1
    return (
        f"{simdi.day} {aylar[simdi.month - 1]} {simdi.year} Saat {simdi.strftime('%H:%M')} "
        f"(Aktif Spor Sezonu: {sezon_bas}-{sezon_bas + 1})"
    )

def web_arastir(sorgu_tr: str, sorgu_en: str) -> str:
    """Turkce ve Ingilizce kaynaklardan genis baglamli canli veri toplar."""
    kanitlar = []
    for etiket, sorgu in [("TR Kaynak", sorgu_tr), ("EN Kaynak", sorgu_en)]:
        if not sorgu:
            continue
        try:
            sonuc = tavily_client.search(
                query=sorgu,
                search_depth="advanced",
                max_results=4,
                include_answer=True
            )
            if sonuc.get("answer"):
                kanitlar.append(f"[{etiket} Ozet]: {sonuc['answer']}")
            for r in sonuc.get("results", []):
                baslik = r.get("title", "")
                tarih = r.get("published_date", "")
                icerik = r.get("content", "")[:1200]
                kanitlar.append(f"[{etiket} | {baslik} | {tarih}]: {icerik}")
        except Exception as e:
            print(f"Tavily ({etiket}) hatasi:", e)
    return "\n".join(kanitlar)

async def metni_sese_cevir_wav(metin: str) -> str:
    """Turkce dogal sesle (AhmetNeural) metni okur ve Base64 MP3/WAV verisi uretir."""
    try:
        iletisim = edge_tts.Communicate(metin, voice="tr-TR-AhmetNeural", rate="+5%")
        ses_parcalari = bytearray()
        async for parca in iletisim.stream():
            if parca["type"] == "audio":
                ses_parcalari.extend(parca["data"])
        return base64.b64encode(bytes(ses_parcalari)).decode("utf-8")
    except Exception as e:
        print("TTS hatasi:", e)
        return ""

@app.get("/")
def saglik_kontrolu():
    return {"durum": "aktif", "mesaj": "Akilli Kapi Zili AI Beyni Hazir Kral!"}

@app.post("/sesli-sor")
async def sesli_sor(audio: UploadFile = File(...), sesli_yanit: bool = False):
    try:
        wav_bytes = await audio.read()
        tarih_bilgisi = guncel_tarih_saat()

        # 1. ADIM: Sesi kelimesi kelimesine Turkce metne dok (ASR)
        asr_yanit = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                (
                    "Ses kaydindaki Turkce konusmayi kelimesi kelimesine aynen yaz. "
                    "Yorum ekleme, soruyu cevaplama. Anlasilir konusma yoksa sadece 'ANLASILMADI' yaz."
                )
            ],
            config=types.GenerateContentConfig(temperature=0.0)
        )
        duyulan_soru = (asr_yanit.text or "").strip()
        print(f"\n[DUYULAN SORU]: {duyulan_soru}")

        if not duyulan_soru or "ANLASILMADI" in duyulan_soru.upper():
            hata_metni = "Sesin tam anlasilmadi Kral, tekrar soyler misin?"
            return JSONResponse({
                "basarili": False,
                "soru": "",
                "cevap": hata_metni,
                "ses_b64": ""
            })

        # 2. ADIM: Akilli Planlayici (Guncel arama gerekiyor mu?)
        gecmis_metin = ""
        if konusma_gecmisi:
            gecmis_metin = "Onceki konusmalar:\n" + "\n".join(
                [f"- Kullanici: {g['soru']} | Asistan: {g['cevap']}" for g in konusma_gecmisi[-4:]]
            )

        plan_istegi = f"""
        {KULLANICI_PROFILI}
        Bugunun tarihi: {tarih_bilgisi}
        {gecmis_metin}
        Kullanicinin yeni sorusu: "{duyulan_soru}"

        Bu soruyu analiz et ve SADECE gecerli bir JSON dondur:
        {{
          "arama_gerekli": true veya false,
          "sorgu_tr": "Guncel bilgi gerekiyorsa tam tarihli/sezonlu Turkce arama sorgusu",
          "sorgu_en": "Guncel bilgi gerekiyorsa UEFA/Transfermarkt/Wikipedia/kuresel kaynaklar icin tam sezonlu Ingilizce sorgu",
          "direkt_cevap": "arama_gerekli false ise kullaniciya verilecek net Turkce cevap"
        }}
        """

        plan_yanit = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=plan_istegi,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json"
            )
        )
        plan = json.loads(plan_yanit.text)
        print(f"[PLAN]: {plan}")

        if not plan.get("arama_gerekli", False) and plan.get("direkt_cevap"):
            final_cevap = plan["direkt_cevap"].strip()
        else:
            # 3. ADIM: Cift Dilli Canli Arastirma + Akil Yurutme (Thinking Aktif!)
            sorgu_tr = plan.get("sorgu_tr") or duyulan_soru
            sorgu_en = plan.get("sorgu_en") or ""
            kanitlar = web_arastir(sorgu_tr, sorgu_en)

            sentez_istegi = f"""
            {KULLANICI_PROFILI}
            Bugunun gercek tarihi: {tarih_bilgisi}
            {gecmis_metin}
            Kullanicinin sorusu: "{duyulan_soru}"

            Toplanan canli web kaynaklari:
            {kanitlar}

            Gorevin:
            1. Kaynaklardaki tarihleri, turnuva asamalarini (eleme turlari + lig/grup asamasi) ve istatistikleri dikkatlice karsilastir.
            2. Eski haftalara ait ara sayilari veya tum zamanlar toplamlarini aktif sezonla karistirma.
            3. Kaynaklarda net bilgi yoksa kesinlikle uydurma, 'Guncel kaynaklarda net bilgi bulamadim Kral' de.
            4. Markdown veya emoji kullanmadan, dogrudan ve net Turkce cevap ver (en fazla 25 kelime).
            """

            sentez_yanit = gemini_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=sentez_istegi,
                config=types.GenerateContentConfig(temperature=0.1)
            )
            final_cevap = (sentez_yanit.text or "Yanit olusturulamadi Kral.").strip()

        # Hafizaya kaydet
        konusma_gecmisi.append({"soru": duyulan_soru, "cevap": final_cevap})
        if len(konusma_gecmisi) > 5:
            konusma_gecmisi.pop(0)

        print(f"[FINAL CEVAP]: {final_cevap}")

        ses_b64 = ""
        if sesli_yanit:
            ses_b64 = await metni_sese_cevir_wav(final_cevap)

        return JSONResponse({
            "basarili": True,
            "soru": duyulan_soru,
            "cevap": final_cevap,
            "ses_b64": ses_b64
        })

    except Exception as e:
        print("Sunucu Hatasi:", e)
        return JSONResponse(
            status_code=500,
            content={"basarili": False, "soru": "", "cevap": f"Sunucu hatasi: {str(e)[:60]}", "ses_b64": ""}
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)