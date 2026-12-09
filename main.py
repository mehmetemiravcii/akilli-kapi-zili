def mikrofon_pcm_normalize(ham_pcm: bytes) -> bytes:
    if len(ham_pcm) < 1600:
        return ham_pcm
    a = array.array("h")
    a.frombytes(ham_pcm[: len(ham_pcm) // 2 * 2])
    n = len(a)
    ort = sum(a) / n
    x = [v - ort for v in a]
    tepe = max(abs(v) for v in x)
    rms = math.sqrt(sum(v * v for v in x) / n) + 1e-6

    if tepe < 12:
        log_ekle("HATA", f"Mikrofon sinyali yok (tepe={int(tepe)}) - INMP441 kablolarini kontrol et")
        return ham_pcm

    kazanc = min(40.0, 5500.0 / rms, 28000.0 / tepe)
    if kazanc <= 1.2:
        return ham_pcm

    cikti = array.array("h")
    for v in x:
        y = int(v * kazanc)
        if y > 32767:
            y = 32767
        elif y < -32767:
            y = -32767
        cikti.append(y)
    return cikti.tobytes()


def wav_standartlastir(ham_veri: bytes) -> bytes:
    if len(ham_veri) > 44 and ham_veri[:4] == b"RIFF":
        return ham_veri
    temiz_pcm = mikrofon_pcm_normalize(ham_veri[: len(ham_veri) // 2 * 2])
    tampon = io.BytesIO()
    with wave.open(tampon, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SES_ORNEK_HIZI)
        wf.writeframes(temiz_pcm)
    return tampon.getvalue()
