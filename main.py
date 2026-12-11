from fastapi import Request, Response
import time

son_kamera_jpeg: bytes = b""
son_kamera_zamani: str = ""
kamera_foto_istegi: bool = False

@app.post("/kamera-yukle")
async def kamera_yukle(request: Request):
    global son_kamera_jpeg, son_kamera_zamani, kamera_foto_istegi
    veri = await request.body()
    if not veri:
        return {"ok": False, "hata": "Bos veri"}
    son_kamera_jpeg = veri
    son_kamera_zamani = time.strftime("%H:%M:%S")
    kamera_foto_istegi = False
    return {"ok": True, "boyut": len(veri), "saat": son_kamera_zamani}

@app.get("/son-fotograf")
async def son_fotograf():
    if not son_kamera_jpeg:
        return Response(status_code=404)
    return Response(
        content=son_kamera_jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"}
    )

@app.post("/kamera-istek")
async def kamera_istek_olustur():
    global kamera_foto_istegi
    kamera_foto_istegi = True
    return {"ok": True, "istek": True}

@app.get("/kamera-istek")
async def kamera_istek_durum():
    return {"istek": kamera_foto_istegi, "son_saat": son_kamera_zamani}
