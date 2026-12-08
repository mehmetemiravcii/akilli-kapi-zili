#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>
#include <math.h>
#include <esp_system.h>
#include <esp_wifi.h>

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  #include <ESP_I2S.h>
  I2SClass i2sIn;   // ILK sirada -> PDM destekli I2S0 kanalini alir
  I2SClass i2sOut;  // IKINCI sirada -> I2S1 kanalini alir
#else
  #include <driver/i2s.h>
#endif

// ==================== AYARLAR ====================
const char* WIFI_ADI   = "redmi note 15 pro";
const char* WIFI_SIFRE = "Emir1903.";
const char* SUNUCU_URL = "https://akilli-kapi-zili.onrender.com";
// =================================================

// ==================== PINLER =====================
#define TFT_CS    10
#define TFT_DC     8
#define TFT_RST    9
#define TFT_MOSI  11
#define TFT_CLK   14

#define I2S_BCLK  15
#define I2S_LRC   16
#define I2S_DOUT  17

#define MIC_CLK    4   // GCVD -> C
#define MIC_DATA   5   // GCVD -> D

#define BOOT_BTN   0   // Basili tut: Sentio ile sesli sohbet
// =================================================

#define ORNEK_HIZI 16000

enum SentioMod {
  MOD_HAZIR,
  MOD_DINLIYOR,
  MOD_DUSUNUYOR,
  MOD_KONUSUYOR,
  MOD_ZIL,
  MOD_ACIL,
  MOD_MUTLU,
  MOD_UYKU
};

Adafruit_ILI9341 tft = Adafruit_ILI9341(TFT_CS, TFT_DC, TFT_RST);

volatile SentioMod aktifMod = MOD_HAZIR;
volatile SentioMod temelIfade = MOD_HAZIR;
volatile bool bootTetiklendi = false;
volatile bool kayitAktif = false;

uint8_t* volatile bekleyenWavTampon = nullptr;
volatile size_t bekleyenWavBoyut = 0;

uint8_t* volatile yanitPcmTampon = nullptr;
volatile size_t yanitPcmBoyut = 0;
volatile bool yanitHazir = false;

volatile bool durumGuncelle = false;
volatile SentioMod hedefMod = MOD_HAZIR;
volatile int bekleyenSesEfekt = 0;
String paylasilanSaat = "--:--";
String paylasilanAltyazi = "BOOT basili tut: Konus";

portMUX_TYPE veriKilidi = portMUX_INITIALIZER_UNLOCKED;
TaskHandle_t agGorevHandle = NULL;

int sonIslenenMesajId = -1;
String ekrandakiSaat = "--:--";
String altAltyazi = "BOOT basili tut: Konus";

unsigned long sonAnimasyon = 0;
unsigned long sonGozKirpma = 0;
unsigned long sonMikTest = 0;
unsigned long uyariBitisZamani = 0;
unsigned long sonWifiDeneme = 0;
int bakisX = 0;
int bakisY = 0;
int animAdim = 0;

void IRAM_ATTR bootKesmesi() {
  bootTetiklendi = true;
}

// ==================== I2S MIKROFON (I2S0) & HOPARLOR (I2S1) ====================
void sesSisteminiBaslat() {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  i2sIn.setPinsPdmRx(MIC_CLK, MIC_DATA);
  i2sIn.begin(I2S_MODE_PDM_RX, ORNEK_HIZI, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO);

  i2sOut.setPins(I2S_BCLK, I2S_LRC, I2S_DOUT);
  i2sOut.begin(I2S_MODE_STD, ORNEK_HIZI, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO);
#else
  i2s_config_t rx_cfg = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX | I2S_MODE_PDM),
    .sample_rate = ORNEK_HIZI,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 6,
    .dma_buf_len = 256,
    .use_apll = false
  };
  i2s_pin_config_t rx_pins = {
    .bck_io_num = I2S_PIN_NO_CHANGE, .ws_io_num = MIC_CLK,
    .data_out_num = I2S_PIN_NO_CHANGE, .data_in_num = MIC_DATA
  };
  i2s_driver_install(I2S_NUM_0, &rx_cfg, 0, NULL);
  i2s_set_pin(I2S_NUM_0, &rx_pins);

  i2s_config_t tx_cfg = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX),
    .sample_rate = ORNEK_HIZI,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
    .channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT,
    .communication_format = I2S_COMM_FORMAT_STAND_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 12,
    .dma_buf_len = 512,
    .use_apll = false,
    .tx_desc_auto_clear = true
  };
  i2s_pin_config_t tx_pins = {
    .bck_io_num = I2S_BCLK, .ws_io_num = I2S_LRC,
    .data_out_num = I2S_DOUT, .data_in_num = I2S_PIN_NO_CHANGE
  };
  i2s_driver_install(I2S_NUM_1, &tx_cfg, 0, NULL);
  i2s_set_pin(I2S_NUM_1, &tx_pins);
#endif
}

void sesTamponGonder(int16_t* tampon, size_t boyut) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  i2sOut.write((uint8_t*)tampon, boyut);
#else
  size_t yazilan;
  i2s_write(I2S_NUM_1, tampon, boyut, &yazilan, portMAX_DELAY);
#endif
}

void sessizlikGonder(int sureMs) {
  int toplamOrnek = (ORNEK_HIZI * sureMs) / 1000;
  int16_t bos[128] = {0};
  int gonderilen = 0;
  while (gonderilen < toplamOrnek) {
    sesTamponGonder(bos, sizeof(bos));
    gonderilen += 64;
  }
}

void notaCal(int frekans, int sureMs, int genlik = 9500) {
  int toplamOrnek = (ORNEK_HIZI * sureMs) / 1000;
  int16_t tampon[128];
  int idx = 0;
  for (int i = 0; i < toplamOrnek; i++) {
    float zarf = 1.0f;
    if (i < 120) zarf = (float)i / 120.0f;
    else if (i > toplamOrnek - 320) zarf = (float)(toplamOrnek - i) / 320.0f;
    float aci = 2.0f * PI * frekans * i / (float)ORNEK_HIZI;
    int16_t ornek = (int16_t)constrain((int32_t)(sin(aci) * genlik * zarf), -32767, 32767);
    tampon[idx++] = ornek;
    tampon[idx++] = ornek;
    if (idx == 128) {
      sesTamponGonder(tampon, sizeof(tampon));
      idx = 0;
    }
  }
  sessizlikGonder(8);
}

void neseliMelodiCal() {
  notaCal(587, 90, 9000);
  notaCal(784, 90, 9000);
  notaCal(1046, 140, 9500);
}

void dingDongCal() {
  notaCal(659, 190, 10000);
  notaCal(523, 280, 10000);
}

void acilAlarmCal() {
  for (int i = 0; i < 3; i++) {
    notaCal(980, 110, 10500);
    notaCal(740, 110, 10500);
  }
}

// ==================== CANLI MIKROFON CUBUGU ====================
void canliMikrofonOlc() {
  int16_t tampon[64];
  size_t okunan = 0;

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  okunan = i2sIn.readBytes((char*)tampon, sizeof(tampon));
#else
  i2s_read(I2S_NUM_0, tampon, sizeof(tampon), &okunan, 10);
#endif

  int ornekSayisi = okunan / 2;
  if (ornekSayisi <= 0) return;

  int64_t toplam = 0;
  for (int i = 0; i < ornekSayisi; i++) toplam += tampon[i];
  int16_t ortalama = (int16_t)(toplam / ornekSayisi);

  int32_t tepeGenlik = 0;
  for (int i = 0; i < ornekSayisi; i++) {
    int32_t fark = abs((int32_t)tampon[i] - ortalama);
    if (fark > tepeGenlik) tepeGenlik = fark;
  }

  tft.drawRect(222, 219, 90, 14, 0x39E7);
  tft.fillRect(223, 220, 88, 12, ILI9341_BLACK);
  int barGenislik = constrain(map(tepeGenlik, 0, 2500, 0, 86), 0, 86);
  if (barGenislik > 0) {
    uint16_t barRenk = (tepeGenlik > 600) ? ILI9341_GREEN : 0x07FF;
    tft.fillRect(224, 221, barGenislik, 10, barRenk);
  }
}

// ==================== SENTIO ROBOT YUZU (YALNIZCA CORE 1) ====================
void ustBarCiz() {
  uint16_t barRenk = 0x0861;
  if (aktifMod == MOD_ACIL) barRenk = 0x6000;
  tft.fillRect(0, 0, 320, 24, barRenk);
  tft.setTextSize(1);
  tft.setCursor(10, 8);

  if (WiFi.status() != WL_CONNECTED) {
    tft.setTextColor(ILI9341_RED);
    tft.print("SENTIO * WI-FI BAGLANIYOR...");
  } else if (aktifMod == MOD_DINLIYOR) {
    tft.setTextColor(ILI9341_GREEN);
    tft.print("SENTIO * SENI DINLIYOR...");
  } else if (aktifMod == MOD_DUSUNUYOR) {
    tft.setTextColor(ILI9341_YELLOW);
    tft.print("SENTIO * DUSUNUYOR...");
  } else if (aktifMod == MOD_KONUSUYOR) {
    tft.setTextColor(ILI9341_CYAN);
    tft.print("SENTIO * KONUSUYOR");
  } else if (aktifMod == MOD_ZIL) {
    tft.setTextColor(ILI9341_ORANGE);
    tft.print("SENTIO * MISAFIR BILDIRIMI!");
  } else if (aktifMod == MOD_ACIL) {
    tft.setTextColor(ILI9341_WHITE);
    tft.print("!!! ACIL DURUM CAGRISI !!!");
  } else if (aktifMod == MOD_UYKU) {
    tft.setTextColor(0x841F);
    tft.print("SENTIO * UYKU MODU (Zzz)");
  } else if (aktifMod == MOD_MUTLU) {
    tft.setTextColor(ILI9341_GREEN);
    tft.print("SENTIO * COK MUTLU!");
  } else {
    tft.setTextColor(ILI9341_LIGHTGREY);
    tft.print("SENTIO * EV KORUYUCUSU");
  }

  tft.setTextColor(ILI9341_WHITE);
  tft.setCursor(276, 8);
  tft.print(ekrandakiSaat);
}

void altBarCiz(const String& metin) {
  altAltyazi = metin;
  uint16_t barRenk = (aktifMod == MOD_ACIL) ? 0x6000 : 0x0861;
  tft.fillRect(0, 212, 320, 28, barRenk);
  tft.drawFastHLine(0, 212, 320, 0x18E3);
  tft.setTextColor(ILI9341_WHITE);
  tft.setTextSize(1);
  tft.setCursor(10, 222);
  String kisa = metin;
  if (kisa.length() > 34) kisa = kisa.substring(0, 31) + "...";
  tft.print(kisa);
}

void agizCizHizli() {
  tft.fillRect(134, 158, 52, 20, ILI9341_BLACK);
  int agizH = (animAdim % 2 == 0) ? 14 : 6;
  tft.fillRoundRect(136, 168 - (agizH / 2), 48, agizH, 6, 0x3FFF);
}

void yuzCiz(bool gozKapali = false) {
  tft.fillRect(30, 32, 260, 174, ILI9341_BLACK);

  uint16_t gozRenk = 0x07FF;
  int solX = 62 + bakisX;
  int sagX = 182 + bakisX;
  int gozY = 58 + bakisY;
  int gozG = 76;
  int gozYuks = 84;

  if (aktifMod == MOD_UYKU) {
    gozRenk = 0x5AEB;
    tft.fillRoundRect(62, 102, 76, 8, 4, gozRenk);
    tft.fillRoundRect(182, 102, 76, 8, 4, gozRenk);
    tft.setTextColor(0x841F);
    tft.setTextSize(2);
    tft.setCursor(245, 52 - (animAdim % 3) * 6);
    tft.print("zZ");
    tft.drawFastHLine(148, 170, 24, gozRenk);
    return;
  }

  if (aktifMod == MOD_MUTLU) {
    gozRenk = 0x07E8;
    tft.fillRoundRect(62, 68, 76, 52, 26, gozRenk);
    tft.fillRect(62, 96, 76, 30, ILI9341_BLACK);
    tft.fillRoundRect(182, 68, 76, 52, 26, gozRenk);
    tft.fillRect(182, 96, 76, 30, ILI9341_BLACK);
    tft.fillRoundRect(136, 162, 48, 12, 6, gozRenk);
    return;
  }

  if (aktifMod == MOD_DINLIYOR) {
    gozRenk = 0x07E8;
    gozG = 82;
    gozYuks = 90;
    solX -= 3;
    sagX -= 3;
  } else if (aktifMod == MOD_DUSUNUYOR) {
    gozRenk = 0xFD20;
    gozYuks = 64;
    gozY += 8;
  } else if (aktifMod == MOD_KONUSUYOR) {
    gozRenk = 0x3FFF;
  } else if (aktifMod == MOD_ZIL) {
    gozRenk = 0xFD20;
    gozG = 80;
    gozYuks = 88;
  } else if (aktifMod == MOD_ACIL) {
    gozRenk = (animAdim % 2 == 0) ? 0xF800 : 0xFFFF;
    gozG = 84;
    gozYuks = 90;
  }

  if (gozKapali) {
    tft.fillRoundRect(solX, gozY + (gozYuks / 2) - 4, gozG, 9, 4, gozRenk);
    tft.fillRoundRect(sagX, gozY + (gozYuks / 2) - 4, gozG, 9, 4, gozRenk);
    return;
  }

  tft.fillRoundRect(solX, gozY, gozG, gozYuks, 20, gozRenk);
  tft.fillRoundRect(sagX, gozY, gozG, gozYuks, 20, gozRenk);

  if (aktifMod != MOD_ACIL) {
    tft.fillCircle(solX + 20, gozY + 20, 7, ILI9341_WHITE);
    tft.fillCircle(sagX + 20, gozY + 20, 7, ILI9341_WHITE);
  }

  if (aktifMod == MOD_KONUSUYOR) {
    int agizH = (animAdim % 2 == 0) ? 14 : 6;
    tft.fillRoundRect(136, 168 - (agizH / 2), 48, agizH, 6, gozRenk);
  } else if (aktifMod == MOD_DINLIYOR) {
    int r = 8 + (animAdim % 3) * 4;
    tft.drawCircle(160, 174, r, ILI9341_GREEN);
    tft.fillCircle(160, 174, 5, ILI9341_GREEN);
  } else if (aktifMod == MOD_DUSUNUYOR) {
    for (int i = 0; i < 3; i++) {
      uint16_t c = (i == (animAdim % 3)) ? ILI9341_YELLOW : 0x4208;
      tft.fillCircle(142 + i * 18, 172, 5, c);
    }
  } else if (aktifMod == MOD_ZIL) {
    tft.fillRoundRect(134, 164, 52, 14, 7, gozRenk);
  } else if (aktifMod == MOD_ACIL) {
    tft.fillRoundRect(126, 160, 68, 20, 8, ILI9341_RED);
  } else {
    tft.drawFastHLine(146, 170, 28, gozRenk);
    tft.drawFastHLine(148, 171, 24, gozRenk);
    tft.drawPixel(145, 169, gozRenk);
    tft.drawPixel(174, 169, gozRenk);
  }
}

void modDegistir(SentioMod yeniMod, const String& altyazi = "") {
  aktifMod = yeniMod;
  ustBarCiz();
  yuzCiz(false);
  if (altyazi.length() > 0) {
    altBarCiz(altyazi);
  }
}

// ==================== BELLEKTEN AKILLI SES CALICI ====================
void tamponPcmCal(uint8_t* pcmVeri, size_t toplamBayt) {
  if (!pcmVeri || toplamBayt < 2) {
    if (pcmVeri) free(pcmVeri);
    return;
  }

  modDegistir(MOD_KONUSUYOR, "Sentio AI yanitliyor...");

  const int16_t* monoOrnekler = (const int16_t*)pcmVeri;
  size_t toplamOrnek = toplamBayt / 2;

  int16_t stereoTampon[256];
  size_t islenen = 0;
  unsigned long sonAgiz = 0;

  while (islenen < toplamOrnek) {
    size_t blok = (toplamOrnek - islenen > 128) ? 128 : (toplamOrnek - islenen);
    for (size_t i = 0; i < blok; i++) {
      float norm = (float)monoOrnekler[islenen + i] / 32768.0f;
      float dengeli = tanhf(norm * 1.90f) * 0.72f;
      int16_t ornek = (int16_t)(dengeli * 32767.0f);

      stereoTampon[i * 2]     = ornek;
      stereoTampon[i * 2 + 1] = ornek;
    }

    sesTamponGonder(stereoTampon, blok * 2 * sizeof(int16_t));
    islenen += blok;

    if (millis() - sonAgiz > 170) {
      sonAgiz = millis();
      animAdim++;
      agizCizHizli();
    }
  }

  free(pcmVeri);
  sessizlikGonder(30);
  modDegistir(temelIfade, "BOOT basili tut: Konus");
}

// ==================== MIKROFON KAYIT (CORE 1) ====================
void wavBaslikYaz(uint8_t* hdr, uint32_t veriBoyutu) {
  uint32_t toplamBoyut = veriBoyutu + 36;
  uint32_t baytHizi = ORNEK_HIZI * 2;
  memcpy(hdr, "RIFF", 4);
  memcpy(hdr + 4, &toplamBoyut, 4);
  memcpy(hdr + 8, "WAVEfmt ", 8);
  uint32_t fmtBoyut = 16;
  uint16_t sesFormat = 1;
  uint16_t kanal = 1;
  uint32_t ornekHizi = ORNEK_HIZI;
  uint16_t blokHiza = 2;
  uint16_t bitDerinlik = 16;
  memcpy(hdr + 16, &fmtBoyut, 4);
  memcpy(hdr + 20, &sesFormat, 2);
  memcpy(hdr + 22, &kanal, 2);
  memcpy(hdr + 24, &ornekHizi, 4);
  memcpy(hdr + 28, &baytHizi, 4);
  memcpy(hdr + 32, &blokHiza, 2);
  memcpy(hdr + 34, &bitDerinlik, 2);
  memcpy(hdr + 36, "data", 4);
  memcpy(hdr + 40, &veriBoyutu, 4);
}

void sesKaydet() {
  if (bekleyenWavTampon != nullptr || yanitHazir) return;

  kayitAktif = true;
  bool psramVar = psramFound();
  float kayitSuresi = psramVar ? 3.5f : 1.6f;
  size_t maxOrnek = (size_t)(ORNEK_HIZI * kayitSuresi);
  size_t maxBayt = maxOrnek * sizeof(int16_t);

  uint8_t* wavTampon = psramVar
    ? (uint8_t*)ps_malloc(maxBayt + 44)
    : (uint8_t*)malloc(maxBayt + 44);

  if (!wavTampon) {
    kayitAktif = false;
    altBarCiz("Bellek yetersiz!");
    return;
  }

  modDegistir(MOD_DINLIYOR, "Konusun... Birakinca gonderilir");
  notaCal(880, 35, 8500);

  uint8_t copTampon[256];
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  i2sIn.readBytes((char*)copTampon, sizeof(copTampon));
#else
  size_t copOkunan = 0;
  i2s_read(I2S_NUM_0, copTampon, sizeof(copTampon), &copOkunan, 10);
#endif

  int16_t* pcmHedef = (int16_t*)(wavTampon + 44);
  size_t kaydedilenBayt = 0;
  unsigned long sonHalka = 0;

  while (digitalRead(BOOT_BTN) == LOW && kaydedilenBayt < maxBayt) {
    size_t kalan = maxBayt - kaydedilenBayt;
    size_t blok = (kalan < 1024) ? kalan : 1024;
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
    size_t okunan = i2sIn.readBytes((char*)((uint8_t*)pcmHedef + kaydedilenBayt), blok);
#else
    size_t okunan = 0;
    i2s_read(I2S_NUM_0, (uint8_t*)pcmHedef + kaydedilenBayt, blok, &okunan, 30);
#endif
    kaydedilenBayt += okunan;

    if (millis() - sonHalka > 160) {
      sonHalka = millis();
      animAdim++;
      yuzCiz(false);
    }
  }

  if (kaydedilenBayt > 4800) {
    kaydedilenBayt -= 1440;
  }
  kaydedilenBayt &= ~((size_t)1);

  size_t ornekSayisi = kaydedilenBayt / 2;
  if (ornekSayisi < 3200) {
    free(wavTampon);
    kayitAktif = false;
    modDegistir(temelIfade, "Kisa basildi, 2 sn basili tutun");
    return;
  }

  int64_t toplam = 0;
  for (size_t i = 0; i < ornekSayisi; i++) toplam += pcmHedef[i];
  int16_t ortalama = (int16_t)(toplam / (int64_t)ornekSayisi);

  int32_t hamTepe = 1;
  size_t baslangicOrnek = (ornekSayisi > 400) ? 200 : 0;
  for (size_t i = baslangicOrnek; i < ornekSayisi; i++) {
    int32_t fark = abs((int32_t)pcmHedef[i] - ortalama);
    if (fark > hamTepe) hamTepe = fark;
  }

  float dinamikKazanc = 25000.0f / (float)hamTepe;
  dinamikKazanc = constrain(dinamikKazanc, 10.0f, 22.0f);

  for (size_t i = 0; i < ornekSayisi; i++) {
    int32_t temiz = (int32_t)((float)(pcmHedef[i] - ortalama) * dinamikKazanc);
    pcmHedef[i] = (int16_t)constrain(temiz, -32767, 32767);
  }

  wavBaslikYaz(wavTampon, kaydedilenBayt);
  bekleyenWavBoyut = kaydedilenBayt + 44;
  bekleyenWavTampon = wavTampon;
  kayitAktif = false;

  modDegistir(MOD_DUSUNUYOR, "Sentio AI yanit hazirliyor...");
  if (agGorevHandle != NULL) {
    xTaskNotifyGive(agGorevHandle);
  }
}

// ==================== AG ISLEMLERI (CORE 0 - EKRANA ASLA DOKUNMAZ) ====================
void ekranBilgisiGonder(SentioMod mod, const String& altyazi, int sesEfekti = 0) {
  portENTER_CRITICAL(&veriKilidi);
  hedefMod = mod;
  paylasilanAltyazi = altyazi;
  if (sesEfekti > 0) bekleyenSesEfekt = sesEfekti;
  durumGuncelle = true;
  portEXIT_CRITICAL(&veriKilidi);
}

bool httpAkisiniBellegeAl(HTTPClient* http) {
  if (yanitHazir || yanitPcmTampon != nullptr) return false;

  WiFiClient* akis = http->getStreamPtr();
  akis->setTimeout(400);

  int sunucuBoyut = http->getSize();
  bool psramVar = psramFound();
  size_t maxBoyut = psramVar ? 320000 : 110000; // PSRAM varsa 10 sn, yoksa 3.5 sn ses

  size_t hedefKapasite = (sunucuBoyut > 0 && (size_t)sunucuBoyut < maxBoyut)
    ? (size_t)sunucuBoyut
    : maxBoyut;

  uint8_t* tampon = psramVar
    ? (uint8_t*)ps_malloc(hedefKapasite)
    : (uint8_t*)malloc(hedefKapasite);

  if (!tampon) return false;

  size_t toplamOkunan = 0;
  unsigned long sonVeri = millis();
  unsigned long baslangic = millis();

  while (toplamOkunan < hedefKapasite && (millis() - baslangic < 30000)) {
    vTaskDelay(1);
    if (sunucuBoyut > 0 && toplamOkunan >= (size_t)sunucuBoyut) break;

    size_t kalan = hedefKapasite - toplamOkunan;
    if (sunucuBoyut > 0 && (toplamOkunan + kalan > (size_t)sunucuBoyut)) {
      kalan = (size_t)sunucuBoyut - toplamOkunan;
    }
    if (kalan > 1024) kalan = 1024;

    int okunan = akis->read(tampon + toplamOkunan, kalan);
    if (okunan > 0) {
      toplamOkunan += okunan;
      sonVeri = millis();
    } else {
      if (!http->connected() && akis->available() == 0) break;
      if (toplamOkunan > 0 && (millis() - sonVeri > 900)) break;
      if (toplamOkunan == 0 && (millis() - baslangic > 5000)) break;
      delay(2);
    }
  }

  toplamOkunan &= ~((size_t)1);
  if (toplamOkunan < 320) {
    free(tampon);
    return false;
  }

  yanitPcmTampon = tampon;
  yanitPcmBoyut = toplamOkunan;
  yanitHazir = true;
  return true;
}

void panelSesIndir() {
  if (WiFi.status() != WL_CONNECTED) return;

  WiFiClientSecure client;
  client.setInsecure();
  client.setHandshakeTimeout(12);

  HTTPClient http;
  http.useHTTP10(true);
  http.setTimeout(25000);

  if (!http.begin(client, String(SUNUCU_URL) + "/ses-pcm")) return;

  if (http.GET() == 200) {
    httpAkisiniBellegeAl(&http);
  }
  http.end();
}

void sesliSoruGonder(uint8_t* wavVeri, size_t toplamBoyut) {
  bool basarili = false;

  if (WiFi.status() == WL_CONNECTED) {
    WiFiClientSecure client;
    client.setInsecure();
    client.setHandshakeTimeout(15);

    HTTPClient http;
    http.useHTTP10(true);
    http.setTimeout(45000);

    if (http.begin(client, String(SUNUCU_URL) + "/sesli-sor")) {
      http.addHeader("Content-Type", "audio/wav");
      int kod = http.POST(wavVeri, toplamBoyut);
      free(wavVeri);
      wavVeri = nullptr;

      if (kod == 200) {
        basarili = httpAkisiniBellegeAl(&http);
      } else if (kod == -11) {
        ekranBilgisiGonder(MOD_DUSUNUYOR, "Yanit sunucudan cekiliyor...");
        http.end();
        panelSesIndir();
        return;
      } else {
        ekranBilgisiGonder(temelIfade, "Sunucu hatasi: " + String(kod));
      }
      http.end();
    }
  }

  if (wavVeri) free(wavVeri);
  if (!basarili && !yanitHazir) {
    ekranBilgisiGonder(temelIfade, "BOOT basili tut: Konus");
  }
}

void sunucuDurumKontrol() {
  if (kayitAktif || yanitHazir) return;

  if (WiFi.status() != WL_CONNECTED) {
    if (millis() - sonWifiDeneme > 8000) {
      sonWifiDeneme = millis();
      WiFi.reconnect();
    }
    return;
  }

  WiFiClientSecure client;
  client.setInsecure();
  client.setHandshakeTimeout(10);

  HTTPClient http;
  http.useHTTP10(true);
  http.setTimeout(10000);

  if (!http.begin(client, String(SUNUCU_URL) + "/durum")) return;

  if (http.GET() == 200) {
    JsonDocument doc;
    DeserializationError err = deserializeJson(doc, http.getStream());
    http.end();

    if (!err) {
      int gelenId = doc["id"] | 0;
      String gelenSaat = String((const char*)(doc["saat"] | "--:--"));
      String gelenTur = String((const char*)(doc["tur"] | "HAZIR"));
      String gelenIfade = String((const char*)(doc["ifade"] | "NORMAL"));
      String gelenMetin = String((const char*)(doc["metin"] | ""));
      bool sesVar = doc["ses_var"] | false;

      portENTER_CRITICAL(&veriKilidi);
      paylasilanSaat = gelenSaat;
      portEXIT_CRITICAL(&veriKilidi);

      if (sonIslenenMesajId == -1) {
        sonIslenenMesajId = gelenId;
      } else if (gelenId > sonIslenenMesajId) {
        sonIslenenMesajId = gelenId;

        if (gelenTur == "ZIL") {
          uyariBitisZamani = millis() + 8000;
          ekranBilgisiGonder(MOD_ZIL, gelenMetin, 2);
        } else if (gelenTur == "ACIL") {
          uyariBitisZamani = millis() + 12000;
          ekranBilgisiGonder(MOD_ACIL, gelenMetin, 3);
        } else {
          if (gelenIfade == "MUTLU") temelIfade = MOD_MUTLU;
          else if (gelenIfade == "UYKU") temelIfade = MOD_UYKU;
          else temelIfade = MOD_HAZIR;

          if (sesVar) {
            panelSesIndir();
          } else {
            ekranBilgisiGonder(temelIfade, gelenMetin, (temelIfade == MOD_MUTLU) ? 1 : 0);
          }
        }
      }
    }
  } else {
    http.end();
  }
}

void agKontrolGorevi(void* param) {
  for (;;) {
    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(1800));
    if (kayitAktif || bootTetiklendi || digitalRead(BOOT_BTN) == LOW) continue;

    if (bekleyenWavTampon != nullptr) {
      uint8_t* gonderilecek = (uint8_t*)bekleyenWavTampon;
      size_t boyut = bekleyenWavBoyut;
      bekleyenWavTampon = nullptr;
      bekleyenWavBoyut = 0;
      sesliSoruGonder(gonderilecek, boyut);
      continue;
    }

    if (aktifMod == MOD_DINLIYOR || aktifMod == MOD_DUSUNUYOR || aktifMod == MOD_KONUSUYOR) continue;
    sunucuDurumKontrol();
  }
}

// ==================== SETUP & LOOP (CORE 1) ====================
void setup() {
  Serial.begin(115200);
  int resetKodu = (int)esp_reset_reason();

  pinMode(BOOT_BTN, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(BOOT_BTN), bootKesmesi, FALLING);

  pinMode(TFT_RST, OUTPUT);
  digitalWrite(TFT_RST, HIGH);
  delay(20);
  digitalWrite(TFT_RST, LOW);
  delay(50);
  digitalWrite(TFT_RST, HIGH);
  delay(150);

  SPI.begin(TFT_CLK, -1, TFT_MOSI, TFT_CS);
  tft.begin(24000000);
  tft.setRotation(1);
  tft.fillScreen(ILI9341_BLACK);

  ustBarCiz();
  yuzCiz(false);
  altBarCiz("Baslatiliyor (R:" + String(resetKodu) + ")");

  sesSisteminiBaslat();

  altBarCiz("Wi-Fi agina baglaniliyor...");
  WiFi.mode(WIFI_STA);
  esp_wifi_set_ps(WIFI_PS_NONE);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  WiFi.persistent(false);
  WiFi.setTxPower(WIFI_POWER_13dBm);
  WiFi.begin(WIFI_ADI, WIFI_SIFRE);

  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
    bakisX = (bakisX == 0) ? 10 : -10;
    yuzCiz(false);
  }

  bakisX = 0;
  modDegistir(MOD_HAZIR, "BOOT basili tut: Konus");
  neseliMelodiCal();

  xTaskCreatePinnedToCore(agKontrolGorevi, "AgGorevi", 20480, NULL, 1, &agGorevHandle, 0);
}

void loop() {
  if (bootTetiklendi || digitalRead(BOOT_BTN) == LOW) {
    bootTetiklendi = false;
    delay(15);
    if (digitalRead(BOOT_BTN) == LOW) {
      sesKaydet();
      while (digitalRead(BOOT_BTN) == LOW) delay(10);
      bootTetiklendi = false;
    }
  }

  if (yanitHazir) {
    uint8_t* sesVeri = (uint8_t*)yanitPcmTampon;
    size_t boyut = yanitPcmBoyut;
    yanitPcmTampon = nullptr;
    yanitPcmBoyut = 0;
    yanitHazir = false;
    tamponPcmCal(sesVeri, boyut);
  }

  String yeniSaat;
  bool saatDegisti = false;
  portENTER_CRITICAL(&veriKilidi);
  if (paylasilanSaat != ekrandakiSaat) {
    yeniSaat = paylasilanSaat;
    saatDegisti = true;
  }
  bool guncelle = durumGuncelle;
  SentioMod yeniMod = hedefMod;
  String yeniYazi = paylasilanAltyazi;
  int efekt = bekleyenSesEfekt;
  durumGuncelle = false;
  bekleyenSesEfekt = 0;
  portEXIT_CRITICAL(&veriKilidi);

  if (saatDegisti) {
    ekrandakiSaat = yeniSaat;
    ustBarCiz();
  }

  if (guncelle) {
    modDegistir(yeniMod, yeniYazi);
    if (efekt == 1) neseliMelodiCal();
    else if (efekt == 2) dingDongCal();
    else if (efekt == 3) acilAlarmCal();
  }

  if ((aktifMod == MOD_ZIL || aktifMod == MOD_ACIL) && millis() > uyariBitisZamani) {
    modDegistir(temelIfade, "BOOT basili tut: Konus");
  }

  if (aktifMod == MOD_HAZIR || aktifMod == MOD_MUTLU || aktifMod == MOD_UYKU) {
    if (millis() - sonMikTest > 150) {
      sonMikTest = millis();
      canliMikrofonOlc();
    }

    if (aktifMod == MOD_HAZIR) {
      if (millis() - sonGozKirpma > 3600) {
        sonGozKirpma = millis();
        yuzCiz(true);
        delay(110);
        yuzCiz(false);
      } else if (millis() - sonAnimasyon > 2200) {
        sonAnimasyon = millis();
        int yonler[] = {0, -8, 0, 8, 0};
        bakisX = yonler[animAdim % 5];
        animAdim++;
        yuzCiz(false);
      }
    } else if (aktifMod == MOD_UYKU) {
      if (millis() - sonAnimasyon > 900) {
        sonAnimasyon = millis();
        animAdim++;
        yuzCiz(false);
      }
    }
  } else if (aktifMod == MOD_ACIL) {
    if (millis() - sonAnimasyon > 350) {
      sonAnimasyon = millis();
      animAdim++;
      yuzCiz(false);
    }
  }

  delay(10);
}
