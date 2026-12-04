#include <WiFi.h>
#include <WiFiUdp.h>
#include "esp_camera.h"
#include "img_converters.h"

// ==================== CAMERA PINS ====================

#define PWDN_GPIO_NUM     -1
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM     5
#define Y9_GPIO_NUM       4
#define Y8_GPIO_NUM       6
#define Y7_GPIO_NUM       7
#define Y6_GPIO_NUM       14
#define Y5_GPIO_NUM       17
#define Y4_GPIO_NUM       21
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM       16
#define VSYNC_GPIO_NUM    1
#define HREF_GPIO_NUM     2
#define PCLK_GPIO_NUM     15
#define SIOD_GPIO_NUM     8
#define SIOC_GPIO_NUM     9

#define LED_GPIO_NUM      47

// ==================== WIFI SETTINGS ====================

const char* ssid = "ESP32_Cam_Net";
const char* password = "password123";

IPAddress piIP(192, 168, 4, 2);

// ==================== STREAM SETTINGS ====================

const uint16_t TX_PORT = 5005;
const uint16_t ECHO_PORT = 5006;

const size_t CHUNK = 1400;
const size_t MAX_FRAME = 30000;
const uint32_t FRAME_INTERVAL_MS = 100;  // 10 fps

WiFiUDP udp;
WiFiUDP echoUdp;

uint16_t frameId = 0;

// ==================== RTT VARIABLES ====================

uint32_t rttSum = 0;
uint32_t rttMax = 0;
uint32_t rttCount = 0;

// ==================== CAMERA INITIALIZATION ====================

void initCamera() {
    camera_config_t config = {};

    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;

    config.pin_d0 = Y2_GPIO_NUM;
    config.pin_d1 = Y3_GPIO_NUM;
    config.pin_d2 = Y4_GPIO_NUM;
    config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM;
    config.pin_d5 = Y7_GPIO_NUM;
    config.pin_d6 = Y8_GPIO_NUM;
    config.pin_d7 = Y9_GPIO_NUM;

    config.pin_xclk = XCLK_GPIO_NUM;
    config.pin_pclk = PCLK_GPIO_NUM;
    config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href = HREF_GPIO_NUM;

    config.pin_sccb_sda = SIOD_GPIO_NUM;
    config.pin_sccb_scl = SIOC_GPIO_NUM;

    config.pin_pwdn = PWDN_GPIO_NUM;
    config.pin_reset = RESET_GPIO_NUM;

    config.xclk_freq_hz = 20000000;

    config.frame_size = FRAMESIZE_96X96;
    config.pixel_format = PIXFORMAT_GRAYSCALE;

    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.jpeg_quality = 12;
    config.fb_count = 1;

    // Initialize camera
    esp_err_t err = esp_camera_init(&config);

    if (err != ESP_OK) {
        Serial.printf(
            "Camera init failed with error 0x%x\n", err
        );

        while (true) {
            delay(1000);
        }
    }

    // Configure camera sensor
    sensor_t* s = esp_camera_sensor_get();

    if (s != nullptr && s->id.PID == OV3660_PID) {
        s->set_vflip(s, 1);
        s->set_brightness(s, 0);
        s->set_saturation(s, -2);
    }

    Serial.println("Camera initialized successfully");
}

// ==================== UDP FRAME TRANSMISSION ====================

void sendFrame(const uint8_t* frameBuf, size_t len) {

    uint8_t total = (len + CHUNK - 1) / CHUNK;
    uint32_t ts = micros();

    for (uint8_t i = 0; i < total; i++) {

        size_t off = i * CHUNK;
        size_t n = min(CHUNK, len - off);

        // 8-byte packet header
        uint8_t h[8] = {
            (uint8_t)(frameId & 0xFF),
            (uint8_t)(frameId >> 8),
            i,
            total,
            (uint8_t)(ts & 0xFF),
            (uint8_t)((ts >> 8) & 0xFF),
            (uint8_t)((ts >> 16) & 0xFF),
            (uint8_t)((ts >> 24) & 0xFF)
        };

        // Send UDP packet
        udp.beginPacket(piIP, TX_PORT);

        udp.write(h, 8);
        udp.write(frameBuf + off, n);

        udp.endPacket();

        delayMicroseconds(600);
    }

    frameId++;
}

// ==================== RTT MEASUREMENT ====================

void pollEcho() {

    int p = echoUdp.parsePacket();

    while (p > 0) {

        if (p == 6) {

            uint8_t e[6];

            if (echoUdp.read(e, 6) == 6) {

                uint32_t ts =
                    (uint32_t)e[2] |
                    ((uint32_t)e[3] << 8) |
                    ((uint32_t)e[4] << 16) |
                    ((uint32_t)e[5] << 24);

                uint32_t rtt = micros() - ts;

                rttSum += rtt;
                rttCount++;

                if (rtt > rttMax) {
                    rttMax = rtt;
                }

                if (rttCount >= 20) {

                    Serial.printf(
                        "RTT avg=%.1f ms max=%.1f ms "
                        "(one-way ~ %.1f ms)\n",
                        rttSum / 1000.0 / rttCount,
                        rttMax / 1000.0,
                        rttSum / 2000.0 / rttCount
                    );

                    rttSum = 0;
                    rttMax = 0;
                    rttCount = 0;
                }
            }

        } else {

            // Discard unexpected packets
            while (echoUdp.available()) {
                echoUdp.read();
            }
        }

        p = echoUdp.parsePacket();
    }
}

// ==================== SETUP ====================

void setup() {

    Serial.begin(115200);
    Serial.setDebugOutput(true);

    delay(1000);

    // Initialize camera
    initCamera();

    // Create ESP32 Wi-Fi access point
    WiFi.mode(WIFI_AP);

    if (!WiFi.softAP(ssid, password)) {

        Serial.println("Failed to create WiFi network");

        while (true) {
            delay(1000);
        }
    }

    WiFi.setSleep(false);

    // Initialize UDP ports
    udp.begin(TX_PORT);
    echoUdp.begin(ECHO_PORT);

    Serial.println("SoftAP started");

    Serial.print("ESP32 IP: ");
    Serial.println(WiFi.softAPIP());

    Serial.print("Destination IP: ");
    Serial.println(piIP);

    Serial.println("Ready to stream live camera frames");
}

// ==================== MAIN LOOP ====================

void loop() {

    uint32_t t0 = millis();

    // Wait for a device to connect to the ESP32 network
    if (WiFi.softAPgetStationNum() == 0) {
        delay(100);
        return;
    }

    // Capture live camera frame
    camera_fb_t* fb = esp_camera_fb_get();

    if (!fb) {

        Serial.println("Camera capture failed");

        delay(10);
        return;
    }

    // Variables for compressed JPEG
    uint8_t* jpegBuf = nullptr;
    size_t jpegLen = 0;

    // Convert grayscale frame into JPEG
    bool converted = frame2jpg(
        fb,
        80,
        &jpegBuf,
        &jpegLen
    );

    // Return original camera frame buffer
    esp_camera_fb_return(fb);

    // Check whether JPEG conversion succeeded
    if (!converted) {

        Serial.println("JPEG conversion failed");

        free(jpegBuf);
        delay(10);
        return;
    }

    // Transmit compressed frame
    if (jpegLen > 0 && jpegLen <= MAX_FRAME) {

        sendFrame(jpegBuf, jpegLen);

    } else {

        Serial.println("Invalid frame size, skipped");
    }

    // Free compressed JPEG buffer
    free(jpegBuf);

    // Check for RTT response
    pollEcho();

    // Maintain target frame rate of 10 fps
    while (millis() - t0 < FRAME_INTERVAL_MS) {

        pollEcho();
        delay(1);
    }
}