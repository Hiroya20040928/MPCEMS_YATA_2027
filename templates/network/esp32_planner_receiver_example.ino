#include <WiFi.h>
#include <WiFiUdp.h>
#include <ArduinoJson.h>

// Reference receiver for a DRIVER ADVISORY display only.  Never connect this
// example directly to throttle, brake or steering actuators.
const char* WIFI_SSID = "REPLACE_ME";
const char* WIFI_PASSWORD = "REPLACE_ME";
const IPAddress ALLOWED_PC_IP(192, 168, 50, 10);
const uint16_t LISTEN_PORT = 52002;
const unsigned long LOCAL_COMMAND_TTL_MS = 2500UL;

WiFiUDP udp;
char packetBuffer[1024];
float speedCmdKmh = 0.0f;
float upperSpeedCmdKmh = 0.0f;
String driveMode = "stop";
String sessionId = "";
uint64_t lastSequence = 0;
unsigned long lastValidPacketMs = 0;
bool commandValid = false;

void forceSafeZero(const char* reason) {
  speedCmdKmh = 0.0f;
  upperSpeedCmdKmh = 0.0f;
  driveMode = reason;
  commandValid = false;
}

void setup() {
  Serial.begin(115200);
  forceSafeZero("startup");
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) delay(500);
  udp.begin(LISTEN_PORT);
}

void loop() {
  const int packetSize = udp.parsePacket();
  if (packetSize > 0 && packetSize < (int)sizeof(packetBuffer)) {
    const IPAddress sender = udp.remoteIP();
    const int len = udp.read(packetBuffer, sizeof(packetBuffer) - 1);
    packetBuffer[max(0, len)] = '\0';
    StaticJsonDocument<1024> doc;
    const DeserializationError err = deserializeJson(doc, packetBuffer);
    const char* type = doc["type"] | "";
    const int version = doc["protocol_version"] | 0;
    const char* incomingSession = doc["session_id"] | "";
    const uint64_t incomingSequence = doc["sequence"] | 0;
    const bool incomingValid = doc["planner"]["command_valid"] | false;
    const bool advisoryOnly = doc["planner"]["advisory_only"] | false;
    const bool newSession = sessionId.length() == 0 || sessionId != String(incomingSession);
    const bool ordered = newSession || incomingSequence > lastSequence;
    if (!err && sender == ALLOWED_PC_IP && String(type) == "planner_command" &&
        version == 2 && strlen(incomingSession) >= 8 && ordered && advisoryOnly) {
      sessionId = String(incomingSession);
      lastSequence = incomingSequence;
      lastValidPacketMs = millis();
      if (incomingValid) {
        speedCmdKmh = max(0.0f, (float)(doc["planner"]["speed_cmd_kmh"] | 0.0f));
        upperSpeedCmdKmh = max(0.0f, (float)(doc["planner"]["upper_speed_cmd_kmh"] | 0.0f));
        driveMode = String((const char*)(doc["planner"]["drive_mode"] | "stop"));
        commandValid = true;
      } else {
        forceSafeZero("remote_not_permitted");
      }
    }
  }

  if (WiFi.status() != WL_CONNECTED ||
      lastValidPacketMs == 0 ||
      (millis() - lastValidPacketMs) > LOCAL_COMMAND_TTL_MS) {
    forceSafeZero("comm_lost");
  }

  // Feed a dedicated advisory display/logger.  Independent vehicle safety and
  // the driver remain the final authority.
  Serial.print("command_valid="); Serial.print(commandValid ? "1" : "0");
  Serial.print(" speed_cmd_kmh="); Serial.print(speedCmdKmh, 1);
  Serial.print(" upper_speed_cmd_kmh="); Serial.print(upperSpeedCmdKmh, 1);
  Serial.print(" drive_mode="); Serial.println(driveMode);
  delay(50);
}
