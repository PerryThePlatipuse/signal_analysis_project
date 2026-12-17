#if !defined(CONFIG_IDF_TARGET_ESP32C3)
#include <M5Unified.h>
#endif
#include <WiFi.h>
#include <WebServer.h>
#include <Preferences.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLE2902.h>
#include "page.h"

#if defined(CONFIG_IDF_TARGET_ESP32C3)
// SuperMini GPIO4 is ADC1_CH4 and remains available with Wi-Fi.
constexpr int ECG_PIN = 4;
constexpr char DEVICE_NAME[] = "ECG-C3";
#else
// StickS3 Hat2 bus: G1 is an ADC1 pin, usable while Wi-Fi is active.
constexpr int ECG_PIN = 1;
constexpr char DEVICE_NAME[] = "ECG-StickS3";
#endif
constexpr uint32_t SAMPLE_US = 4000;
constexpr uint32_t CAPACITY = 4096;
struct Sample { uint32_t seq, us; uint16_t adc; bool rec; };
Sample samples[CAPACITY];
portMUX_TYPE lock = portMUX_INITIALIZER_UNLOCKED;
uint32_t nextSeq = 0, missed = 0;
bool recording = false;
char wifiPass[13];
WebServer server(80);
Preferences prefs;
BLECharacteristic *bleData = nullptr;
volatile bool bleConnected = false;
const char *SERVICE_UUID = "54f00001-9a9f-4aa2-b170-2d117753b001";
const char *DATA_UUID = "54f00002-9a9f-4aa2-b170-2d117753b001";
const char *COMMAND_UUID = "54f00003-9a9f-4aa2-b170-2d117753b001";
class ServerEvents : public BLEServerCallbacks {
  void onConnect(BLEServer *) override { bleConnected = true; }
  void onDisconnect(BLEServer *) override { bleConnected = false; BLEDevice::startAdvertising(); }
};
class CommandEvents : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic *c) override {
    String v = c->getValue();
    if (v.length() && (v[0] == '0' || v[0] == '1')) {
      portENTER_CRITICAL(&lock); recording = (v[0] == '1'); portEXIT_CRITICAL(&lock);
    }
  }
};

void sampler(void *) {
  uint32_t due = micros();
  for (;;) {
    uint32_t now = micros();
    if ((int32_t)(now - due) < 0) { if ((uint32_t)(due - now) > 1500) vTaskDelay(1); else delayMicroseconds(100); continue; }
    if ((uint32_t)(now - due) >= SAMPLE_US) {
      uint32_t skips = (now - due) / SAMPLE_US;
      portENTER_CRITICAL(&lock); missed += skips; portEXIT_CRITICAL(&lock);
      due += skips * SAMPLE_US;
    }
    uint16_t value = analogRead(ECG_PIN);
    uint32_t measured = micros();
    portENTER_CRITICAL(&lock);
    uint32_t n = nextSeq++;
    samples[n % CAPACITY] = {n, measured, value, recording};
    portEXIT_CRITICAL(&lock);
    due += SAMPLE_US;
  }
}
void handleData() {
  uint32_t start = server.hasArg("after") ? strtoul(server.arg("after").c_str(), nullptr, 10) : 0;
  uint32_t end, lost, skipped;
  bool rec;
  portENTER_CRITICAL(&lock);
  end = nextSeq; skipped = missed; rec = recording;
  portEXIT_CRITICAL(&lock);
  uint32_t oldest = end > CAPACITY ? end - CAPACITY : 0;
  lost = start < oldest ? oldest - start : 0;
  if (start < oldest) start = oldest;
  if (start > end) start = end;
  // Bound response size and leave the rest for the next poll.
  if (end - start > 400) end = start + 400;
  String out; out.reserve(12000);
  out = "{\"next\":" + String(end) + ",\"lost\":" + String(lost) + ",\"missed\":" + String(skipped) + ",\"recording\":" + (rec ? "true" : "false") + ",\"samples\":[";
  bool first = true;
  for (uint32_t i = start; i < end; i++) {
    Sample s;
    portENTER_CRITICAL(&lock); s = samples[i % CAPACITY]; portEXIT_CRITICAL(&lock);
    if (s.seq != i) continue;
    if (!first) out += ','; first = false;
    out += '[' + String(s.seq) + ',' + String(s.us) + ',' + String(s.adc) + ',' + (s.rec ? '1' : '0') + ']';
  }
  out += "]}";
  server.sendHeader("Cache-Control", "no-store");
  server.send(200, "application/json", out);
}
void setup() {
  Serial.begin(115200);
#if !defined(CONFIG_IDF_TARGET_ESP32C3)
  auto cfg = M5.config(); M5.begin(cfg);
  M5.Display.setRotation(1);
#endif
  analogReadResolution(12); analogSetPinAttenuation(ECG_PIN, ADC_11db);
  uint64_t mac = ESP.getEfuseMac();
  snprintf(wifiPass, sizeof(wifiPass), "ecg%08lX", (unsigned long)(mac & 0xffffffff));
  WiFi.mode(WIFI_AP_STA);
  WiFi.softAP(DEVICE_NAME, wifiPass, 1, 0, 2);
  prefs.begin("ecg-wifi", false);
  String ssid = prefs.getString("ssid", "");
  String password = prefs.getString("password", "");
  if (ssid.length()) WiFi.begin(ssid.c_str(), password.c_str());
  server.on("/", HTTP_GET, [](){ server.send_P(200, "text/html; charset=utf-8", PAGE); });
  server.on("/api/data", HTTP_GET, handleData);
  server.on("/api/wifi", HTTP_POST, [](){
    String ssid = server.arg("ssid"), pass = server.arg("password");
    if (!ssid.length() || ssid.length() > 32 || pass.length() > 63) { server.send(400, "text/plain", "Invalid Wi-Fi settings"); return; }
    prefs.putString("ssid", ssid); prefs.putString("password", pass);
    server.send(200, "text/plain", "OK");
    WiFi.disconnect(); WiFi.begin(ssid.c_str(), pass.c_str());
  });
  server.on("/api/record", HTTP_POST, [](){
    bool on = server.arg("on") == "1";
    portENTER_CRITICAL(&lock); recording = on; portEXIT_CRITICAL(&lock);
    server.send(200, "text/plain", "OK");
  });
  server.begin();
  BLEDevice::init(DEVICE_NAME);
  BLEServer *bleServer = BLEDevice::createServer();
  bleServer->setCallbacks(new ServerEvents());
  BLEService *service = bleServer->createService(SERVICE_UUID);
  bleData = service->createCharacteristic(DATA_UUID, BLECharacteristic::PROPERTY_NOTIFY);
  bleData->addDescriptor(new BLE2902());
  auto cmd = service->createCharacteristic(COMMAND_UUID, BLECharacteristic::PROPERTY_WRITE);
  cmd->setCallbacks(new CommandEvents());
  service->start();
  BLEDevice::getAdvertising()->addServiceUUID(SERVICE_UUID);
  BLEDevice::startAdvertising();
  xTaskCreatePinnedToCore(sampler, "ecg", 4096, nullptr, 2, nullptr, 0);
}
void loop() {
#if !defined(CONFIG_IDF_TARGET_ESP32C3)
  M5.update();
  if (M5.BtnA.wasPressed()) {
    portENTER_CRITICAL(&lock); recording = !recording; portEXIT_CRITICAL(&lock);
  }
#endif
  server.handleClient();
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '0' || c == '1') {
      portENTER_CRITICAL(&lock); recording = (c == '1'); portEXIT_CRITICAL(&lock);
    }
#if defined(CONFIG_IDF_TARGET_ESP32C3)
    if (c == '?') {
      Serial.printf("INFO,AP,%s,PASSWORD,%s,SETUP,192.168.4.1\n", DEVICE_NAME, wifiPass);
      if (WiFi.status() == WL_CONNECTED) Serial.printf("INFO,LAN,%s\n", WiFi.localIP().toString().c_str());
      else Serial.println("INFO,LAN,NOT_CONNECTED");
    }
#endif
  }
  static uint32_t serialCursor = 0;
  uint32_t serialEnd, serialMissed;
  portENTER_CRITICAL(&lock); serialEnd = nextSeq; serialMissed = missed; portEXIT_CRITICAL(&lock);
  if (serialEnd - serialCursor > CAPACITY) serialCursor = serialEnd - CAPACITY;
  for (int batch = 0; serialCursor < serialEnd && batch < 24 && Serial.availableForWrite() >= 60; ++batch) {
    Sample s;
    portENTER_CRITICAL(&lock); s = samples[serialCursor % CAPACITY]; portEXIT_CRITICAL(&lock);
    if (s.seq == serialCursor) Serial.printf("S,%lu,%lu,%u,%u,%lu\n", (unsigned long)s.seq, (unsigned long)s.us, s.adc, s.rec ? 1 : 0, (unsigned long)serialMissed);
    ++serialCursor;
  }
  static uint32_t bleCursor = 0;
  if (!bleConnected) bleCursor = serialEnd;
  if (bleConnected && serialEnd - bleCursor > CAPACITY - 2) bleCursor = serialEnd - CAPACITY + 2;
  if (bleConnected && serialEnd - bleCursor >= 2) {
    Sample a, b;
    portENTER_CRITICAL(&lock); a = samples[bleCursor % CAPACITY]; b = samples[(bleCursor+1) % CAPACITY]; portEXIT_CRITICAL(&lock);
    if (a.seq == bleCursor && b.seq == bleCursor+1) {
      uint8_t packet[15];
      uint16_t delta = (uint16_t)min((uint32_t)(b.us - a.us), (uint32_t)65535);
      memcpy(packet, &a.seq, 4); memcpy(packet+4, &a.us, 4); memcpy(packet+8, &delta, 2);
      memcpy(packet+10, &a.adc, 2); memcpy(packet+12, &b.adc, 2);
      packet[14] = (a.rec ? 1 : 0) | (b.rec ? 2 : 0);
      bleData->setValue(packet, sizeof(packet)); bleData->notify();
    }
    bleCursor += 2;
  }
#if !defined(CONFIG_IDF_TARGET_ESP32C3)
  static uint32_t last = 0;
  if (millis() - last >= 300) {
    last = millis();
    bool rec; uint32_t n; uint16_t value = 0;
    portENTER_CRITICAL(&lock); rec = recording; n = nextSeq; if (n) value = samples[(n-1)%CAPACITY].adc; portEXIT_CRITICAL(&lock);
    M5.Display.fillScreen(0x0862);
    M5.Display.setTextSize(2); M5.Display.setTextColor(TFT_WHITE); M5.Display.setCursor(8, 6); M5.Display.print("ECG  ");
    M5.Display.setTextColor(rec ? TFT_RED : TFT_CYAN); M5.Display.println(rec ? "REC" : "LIVE");
    M5.Display.setTextSize(1); M5.Display.setTextColor(TFT_WHITE);
    M5.Display.setCursor(8, 32); M5.Display.println("Wi-Fi: ECG-StickS3");
    M5.Display.setCursor(8, 47); M5.Display.printf("Password: %s", wifiPass);
    M5.Display.setCursor(8, 62);
    if (WiFi.status() == WL_CONNECTED) M5.Display.printf("LAN: %s", WiFi.localIP().toString().c_str());
    else M5.Display.println("Setup: 192.168.4.1");
    M5.Display.setCursor(8, 80); M5.Display.printf("G1 ADC: %u  |  250 Hz", value);
    M5.Display.setCursor(8, 99); M5.Display.println("BLE + WiFi | Btn: record");
  }
#endif
  delay(1);
}
