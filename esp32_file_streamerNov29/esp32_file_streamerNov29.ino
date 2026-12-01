#include <LittleFS.h>
#include <WiFi.h>
#include <WiFiUdp.h>

const char* ssid = "ESP32_Cam_Net";
const char* password = "password123";
const char* filePath = "/clip.mjpeg";

IPAddress piIP(192, 168, 4, 2);
const uint16_t TX_PORT = 5005;
const uint16_t ECHO_PORT = 5006;
const size_t CHUNK = 1400;
const size_t MAX_FRAME = 30000;
const uint32_t FRAME_INTERVAL_MS = 100;  // 10 fps

WiFiUDP udp;
WiFiUDP echoUdp;
uint8_t* frameBuf;
uint8_t blk[512];
size_t blkLen = 0, blkPos = 0;
File file;
uint16_t frameId = 0;

uint32_t rttSum = 0, rttMax = 0, rttCount = 0;

int nextByte() {
  if (blkPos >= blkLen) {
    blkLen = file.read(blk, sizeof(blk));
    blkPos = 0;
    if (blkLen == 0) return -1;
  }
  return blk[blkPos++];
}

// Returns frame length, 0 at end of file, (size_t)-1 if frame too big (skipped)
size_t readFrame() {
  int prev = -1, b;
  while ((b = nextByte()) >= 0) {
    if (prev == 0xFF && b == 0xD8) break;  // start of JPEG
    prev = b;
  }
  if (b < 0) return 0;

  size_t len = 0;
  bool overflow = false;
  frameBuf[len++] = 0xFF;
  frameBuf[len++] = 0xD8;
  prev = 0xD8;
  while ((b = nextByte()) >= 0) {
    if (len < MAX_FRAME) frameBuf[len++] = b; else overflow = true;
    if (prev == 0xFF && b == 0xD9) break;  // end of JPEG
    prev = b;
  }
  if (b < 0) return 0;
  return overflow ? (size_t)-1 : len;
}

void sendFrame(size_t len) {
  uint8_t total = (len + CHUNK - 1) / CHUNK;
  uint32_t ts = micros();
  for (uint8_t i = 0; i < total; i++) {
    size_t off = i * CHUNK;
    size_t n = min(CHUNK, len - off);
    uint8_t h[8] = {
      (uint8_t)(frameId & 0xFF), (uint8_t)(frameId >> 8), i, total,
      (uint8_t)(ts & 0xFF), (uint8_t)((ts >> 8) & 0xFF),
      (uint8_t)((ts >> 16) & 0xFF), (uint8_t)((ts >> 24) & 0xFF)
    };
    udp.beginPacket(piIP, TX_PORT);
    udp.write(h, 8);
    udp.write(frameBuf + off, n);
    udp.endPacket();
    delayMicroseconds(600);
  }
  frameId++;
}

void pollEcho() {
  int p = echoUdp.parsePacket();
  while (p >= 6) {
    uint8_t e[6];
    echoUdp.read(e, 6);
    uint32_t ts = e[2] | (e[3] << 8) | (e[4] << 16) | ((uint32_t)e[5] << 24);
    uint32_t rtt = micros() - ts;
    rttSum += rtt; rttCount++;
    if (rtt > rttMax) rttMax = rtt;
    if (rttCount >= 20) {
      Serial.printf("RTT avg=%.1f ms max=%.1f ms (one-way ~ %.1f ms)\n",
                    rttSum / 1000.0 / rttCount, rttMax / 1000.0,
                    rttSum / 2000.0 / rttCount);
      rttSum = 0; rttMax = 0; rttCount = 0;
    }
    p = echoUdp.parsePacket();
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);
  frameBuf = (uint8_t*)malloc(MAX_FRAME);
  if (!LittleFS.begin(true) || !LittleFS.exists(filePath)) {
    Serial.println("LittleFS mount failed or /clip.mjpeg missing");
    while (true);
  }
  WiFi.softAP(ssid, password);
  WiFi.setSleep(false);
  udp.begin(TX_PORT);
  echoUdp.begin(ECHO_PORT);
  Serial.println("SoftAP up (192.168.4.1). Streaming JPEG frames to 192.168.4.2:5005");
}

void loop() {
  file = LittleFS.open(filePath, "r");
  blkLen = blkPos = 0;
  int sent = 0;
  while (true) {
    uint32_t t0 = millis();
    size_t len = readFrame();
    if (len == 0) break;
    if (len == (size_t)-1) { Serial.println("Frame too big, skipped"); continue; }
    sendFrame(len);
    sent++;
    pollEcho();
    while (millis() - t0 < FRAME_INTERVAL_MS) { pollEcho(); delay(1); }
  }
  file.close();
  if (sent == 0) Serial.println("No JPEG frames found - clip.mjpeg is not real MJPEG!");
  else Serial.printf("Pass done: %d frames sent\n", sent);
  delay(500);
}