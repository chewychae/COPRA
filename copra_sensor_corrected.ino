// ==============================================
// Copra Dryness Hybrid Model with Firebase & LCD
// Engr. Jamie Eduardo Rosal, MSCpE
// Updated with Logistic Regression Computation
// ==============================================

#define ENABLE_USER_AUTH
#define ENABLE_DATABASE
#define ENABLE_FIRESTORE

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <FirebaseJson.h>
#include <FirebaseClient.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <math.h>

// ================================
// Logistic Regression Parameters
// ================================
// --- StandardScaler parameters (FROM PYTHON) ---
#define SCALER_MEAN  2765.561059
#define SCALER_STD   1084.374704

// --- Logistic regression coefficients ---
#define B0_WET       0.716197
#define B1_WET      -7.581082
#define B0_DRY       3.074882
#define B1_DRY      -1.070534
#define B0_OVERDRY  -3.791080
#define B1_OVERDRY   8.651616

// ===== WiFi Configuration =====
#define WIFI_SSID "realme 6"
#define WIFI_PASSWORD "12345678"

// ===== Firebase Configuration =====
#define FIREBASE_API_KEY      "AIzaSyC_1OSB9dQWQ1qgozw74KBm6adsKx0RSME"
#define FIREBASE_DATABASE_URL "https://copra-classifier-default-rtdb.asia-southeast1.firebasedatabase.app/"
#define FIREBASE_PROJECT_ID   "copra-classifier"
#define FIREBASE_USER_EMAIL   "copramoisturesensor@gmail.com"
#define FIREBASE_USER_PASS    "copraproject"

// ===== Pin Definitions =====
#define SENSOR_PIN 35
#define STATUS_LED 2
#define BUTTON_PIN 33

#define LED_OVER_DRIED 25
#define LED_PERFECT 26
#define LED_UNDER_DRIED 27

// ===== LCD Configuration =====
#define LCD_ADDRESS 0x27
#define LCD_COLUMNS 16
#define LCD_ROWS 2
LiquidCrystal_I2C lcd(LCD_ADDRESS, LCD_COLUMNS, LCD_ROWS);
bool lcdAvailable = false;

// ===== Timing Constants =====
#define BUTTON_DEBOUNCE_DELAY 50
#define WIFI_CHECK_INTERVAL 2000
#define SENSOR_READ_INTERVAL 1500
#define LCD_MESSAGE_DURATION 3000

// ===== Pending Readings Queue =====
#define MAX_PENDING_READINGS 50

struct PendingReading {
  String moistureRange;
  int calibratedRaw;
  char status[20];
  unsigned long timestamp;
  bool isValid;
  bool wasOffline;
};

struct LatestReading {
  String moistureRange;
  int calibratedRaw;
  char status[20];
  unsigned long timestamp;
  bool hasData;
} latestReading = {"", 0, "", 0, false};

// ================================
// Prediction Result Structure
// ================================
struct PredictionResult {
  int classIndex;  // 0=WET, 1=DRY, 2=OVERDRY
  float pWet;
  float pDry;
  float pOverdry;
  String status;
  String moistureRange;
};

PendingReading pendingReadings[MAX_PENDING_READINGS];
int pendingReadingCount = 0;
unsigned long lastProcessAttempt = 0;
const unsigned long PROCESS_RETRY_INTERVAL = 5000;

// ===== Button Handling =====
int lastButtonState = HIGH;
int buttonState = HIGH;
unsigned long lastDebounceTime = 0;
bool buttonPressed = false;

// ===== Reconnection State Machine =====
enum ReconnectState {
  RECONNECT_IDLE,
  RECONNECT_WIFI,
  RECONNECT_AUTH,
  RECONNECT_READY
};
ReconnectState reconnectState = RECONNECT_IDLE;
unsigned long reconnectStateStartTime = 0;

// ===== Firebase Objects =====
WiFiClientSecure ssl_client;
using AsyncClient = AsyncClientClass;
AsyncClient aClient(ssl_client);
FirebaseApp app;
RealtimeDatabase Database;
Firestore::Documents Docs;
UserAuth user_auth(FIREBASE_API_KEY, FIREBASE_USER_EMAIL, FIREBASE_USER_PASS);

// ===== State Variables =====
int lastSensorValue = -1;
String lastMoistureRange = "";
bool wifiConnected = false;
bool firebaseReady = false;
unsigned long lastWiFiCheck = 0;
unsigned long lastSensorRead = 0;
unsigned long lcdMessageStart = 0;
bool showingSystemMessage = false;

bool wasZero = true;
int currentReadingCount = 0;
bool sendAllReadings = true;

enum LCDState { LCD_INIT, LCD_WIFI, LCD_FIREBASE, LCD_READING };
LCDState lcdState = LCD_READING;

// ===== Function Declarations =====
void turnOffAllStatusLEDs();
void showSystemMessage(const char* line1, const char* line2);
void sendReadingToFirebase(int calibratedRaw, const char* status, const String& moistureRange);
void printWiFiInfo();
PredictionResult predictDryness(float rawSensorValue);
float standardize(float rawValue);

// ================================
// StandardScaler Function
// ================================
float standardize(float rawValue) {
  return (rawValue - SCALER_MEAN) / SCALER_STD;
}

// ================================
// Logistic Regression Prediction
// ================================
PredictionResult predictDryness(float rawSensorValue) {
  PredictionResult result;
  
  float x = standardize(rawSensorValue);
  
  float expWet     = exp(B0_WET      + B1_WET      * x);
  float expDry     = exp(B0_DRY      + B1_DRY      * x);
  float expOverdry = exp(B0_OVERDRY  + B1_OVERDRY  * x);
  
  float denom = expWet + expDry + expOverdry;
  
  result.pWet     = expWet     / denom;
  result.pDry     = expDry     / denom;
  result.pOverdry = expOverdry / denom;
  
  // Determine class
  if (result.pWet > result.pDry && result.pWet > result.pOverdry) {
    result.classIndex = 0;
    result.status = "Under Dried";
    result.moistureRange = ">14%";
  } else if (result.pDry > result.pWet && result.pDry > result.pOverdry) {
    result.classIndex = 1;
    result.status = "Perfectly Dried";
    result.moistureRange = "~6%-13%";
  } else {
    result.classIndex = 2;
    result.status = "Overdried";
    result.moistureRange = "<6%";
  }
  
  return result;
}

// ===== Helper Functions =====

void turnOffAllStatusLEDs() {
  digitalWrite(LED_OVER_DRIED, LOW);
  digitalWrite(LED_PERFECT, LOW);
  digitalWrite(LED_UNDER_DRIED, LOW);
}

void updateStatusLEDs(const char* status) {
  turnOffAllStatusLEDs();
  
  if (strcmp(status, "Overdried") == 0) {
    digitalWrite(LED_OVER_DRIED, HIGH);
    Serial.println("🔴 LED: Over Dried");
  } else if (strcmp(status, "Perfectly Dried") == 0) {
    digitalWrite(LED_PERFECT, HIGH);
    Serial.println("🟢 LED: Perfectly Dried");
  } else if (strcmp(status, "Under Dried") == 0) {
    digitalWrite(LED_UNDER_DRIED, HIGH);
    Serial.println("🟡 LED: Under Dried");
  }
}

// ===== Firebase Callbacks =====

void processFirestoreResult(AsyncResult &aResult) {
  if (!aResult.isResult()) return;

  if (aResult.isError()) {
    Serial.printf("❌ Firestore Error: %s\n", aResult.error().message().c_str());
  } else if (aResult.available()) {
    Serial.println("✅ Data sent to Firestore successfully");
    showSystemMessage("Saved!", "Data stored");
  }
}

void processFirebaseResult(AsyncResult &aResult) {
  if (!aResult.isResult()) return;

  if (aResult.isError()) {
    Serial.printf("❌ Firebase Error: %s\n", aResult.error().message().c_str());
    firebaseReady = false;
    reconnectState = RECONNECT_AUTH;
    reconnectStateStartTime = millis();
  } else if (aResult.available()) {
    if (aResult.uid().indexOf("RTDB_Set") != -1) {
      Serial.println("✅ Data updated successfully");
      firebaseReady = true;
    }
  }
}

// ===== LCD Functions =====

bool initLCD() {
  Wire.begin();
  Wire.beginTransmission(LCD_ADDRESS);
  byte error = Wire.endTransmission();

  if (error == 0) {
    lcd.init();
    lcd.backlight();
    lcdAvailable = true;
    Serial.println("✅ LCD initialized");
    return true;
  } else {
    lcdAvailable = false;
    Serial.println("⚠️ LCD not detected");
    return false;
  }
}

void safeLCDClear() {
  if (lcdAvailable) {
    lcd.clear();
  }
}

void safeLCDPrint(int col, int row, const char* text) {
  if (lcdAvailable) {
    lcd.setCursor(col, row);
    lcd.print(text);
  }
}

void showSystemMessage(const char* line1, const char* line2) {
  safeLCDClear();
  safeLCDPrint(0, 0, line1);
  safeLCDPrint(0, 1, line2);
  lcdMessageStart = millis();
  showingSystemMessage = true;
}

void showInitializing() {
  showSystemMessage("Copra Dryness", "Initializing...");
  lcdState = LCD_INIT;
}

void showWiFiConnecting() {
  showSystemMessage("Connecting WiFi", "Please wait...");
}

void showWiFiConnected() {
  showSystemMessage("WiFi Connected", "Syncing...");
  lcdState = LCD_WIFI;
}

void showFirebaseConnected() {
  showSystemMessage("Firebase OK", "Ready!");
  lcdState = LCD_FIREBASE;
}

void showReading(int calibratedRaw, const String& moistureRange, const char* status) {
  if (!lcdAvailable) return;
  
  safeLCDClear();
  
  // Get status abbreviation
  String statusCode;
  if (strcmp(status, "Under Dried") == 0) {
    statusCode = "UD";
  } else if (strcmp(status, "Perfectly Dried") == 0) {
    statusCode = "PD";
  } else if (strcmp(status, "Overdried") == 0) {
    statusCode = "OD";
  }
  
  // Line 1: R: 2303    S: OD
  char line1[17];
  snprintf(line1, sizeof(line1), "R:%-4d    S: %s", calibratedRaw, statusCode.c_str());
  safeLCDPrint(0, 0, line1);
  
  // Fill remaining space
  int len1 = strlen(line1);
  for (int i = len1; i < 16; i++) {
    lcd.print(" ");
  }
  
  // Line 2: M: >14%
  char line2[17];
  snprintf(line2, sizeof(line2), "M: %s", moistureRange.c_str());
  safeLCDPrint(0, 1, line2);
  
  int len2 = strlen(line2);
  for (int i = len2; i < 16; i++) {
    lcd.print(" ");
  }
  
  lcdState = LCD_READING;
  showingSystemMessage = false;
}

void updateLCDDisplay() {
  unsigned long now = millis();
  if (showingSystemMessage && (now - lcdMessageStart >= LCD_MESSAGE_DURATION)) {
    showingSystemMessage = false;
    if (lastMoistureRange != "" && latestReading.hasData) {
      showReading(latestReading.calibratedRaw, latestReading.moistureRange, latestReading.status);
    }
  }
}

// ===== Data Storage Functions =====

void updateLatestReading(int calibratedRaw, const String& moistureRange, const char* status) {
  latestReading.calibratedRaw = calibratedRaw;
  latestReading.moistureRange = moistureRange;
  strncpy(latestReading.status, status, sizeof(latestReading.status) - 1);
  latestReading.timestamp = millis();
  latestReading.hasData = true;
}

void sendToFirestore() {
  if (!latestReading.hasData) {
    Serial.println("⚠️ No reading available to send");
    showSystemMessage("No Data", "Take reading first");
    return;
  }

  if (!wifiConnected || !app.ready()) {
    Serial.println("❌ Firebase not ready");
    showSystemMessage("Not Connected", "Check WiFi");
    return;
  }

  Serial.println("🔘 Button pressed - Sending to Firestore...");
  showSystemMessage("Sending...", "Please wait");

  Values::IntegerValue calibratedRawValue(latestReading.calibratedRaw);
  Values::StringValue moistureValue(latestReading.moistureRange.c_str());
  Values::StringValue statusValue(latestReading.status);
  
  Document<Values::Value> doc("calibratedRaw", Values::Value(calibratedRawValue));
  doc.add("moistureRange", Values::Value(moistureValue));
  doc.add("status", Values::Value(statusValue));
  
  String collectionId = "copra_readings";
  String documentId = String(latestReading.timestamp);
  
  Serial.printf("📤 Firestore Collection: %s\n", collectionId.c_str());
  Serial.printf("📤 Document ID: %s\n", documentId.c_str());
  Serial.printf("📦 Data: Calibrated Raw %d | %s - %s\n", 
                latestReading.calibratedRaw, latestReading.moistureRange.c_str(), latestReading.status);
  
  Docs.createDocument(aClient, Firestore::Parent(FIREBASE_PROJECT_ID), 
                     collectionId, documentId, DocumentMask(), doc, 
                     processFirestoreResult);
}

void handleButton() {
  int reading = digitalRead(BUTTON_PIN);
  
  if (reading != lastButtonState) {
    lastDebounceTime = millis();
  }
  
  if ((millis() - lastDebounceTime) > BUTTON_DEBOUNCE_DELAY) {
    if (reading != buttonState) {
      buttonState = reading;
      
      if (buttonState == LOW) {
        buttonPressed = true;
        Serial.println("🔘 Button pressed!");
        sendToFirestore();
      }
    }
  }
  
  lastButtonState = reading;
}

void storePendingReading(int calibratedRaw, const String& moistureRange, const char* status) {
  if (pendingReadingCount >= MAX_PENDING_READINGS) {
    Serial.println("❌ Queue full! Removing oldest reading");
    for (int i = 0; i < pendingReadingCount - 1; i++) {
      pendingReadings[i] = pendingReadings[i + 1];
    }
    pendingReadingCount--;
  }

  pendingReadings[pendingReadingCount].calibratedRaw = calibratedRaw;
  pendingReadings[pendingReadingCount].moistureRange = moistureRange;
  strncpy(pendingReadings[pendingReadingCount].status, status, sizeof(pendingReadings[pendingReadingCount].status) - 1);
  pendingReadings[pendingReadingCount].timestamp = millis();
  pendingReadings[pendingReadingCount].isValid = true;
  pendingReadings[pendingReadingCount].wasOffline = true;
  pendingReadingCount++;

  Serial.printf("💾 Reading queued (Total: %d)\n", pendingReadingCount);
}

void sendReadingToFirebase(int calibratedRaw, const char* status, const String& moistureRange) {
  if (!wifiConnected || !app.ready()) {
    Serial.println("❌ Firebase unavailable");
    return;
  }

  String rtPath = "/copra_readings/latest";
  FirebaseJson json;
  json.set("calibratedRaw", calibratedRaw);
  json.set("moistureRange", moistureRange.c_str());
  json.set("status", status);

  String jsonStr;
  json.toString(jsonStr);
  
  Serial.printf("📤 Sending to Firebase: Calibrated Raw %d | %s | %s\n", calibratedRaw, moistureRange.c_str(), status);
  
  Database.set<object_t>(aClient, rtPath.c_str(), object_t(jsonStr), 
                        processFirebaseResult, "RTDB_Set_Copra");
}

void processPendingReadings() {
  if (pendingReadingCount == 0 || !wifiConnected || !app.ready() || !firebaseReady) {
    return;
  }

  if (millis() - lastProcessAttempt < PROCESS_RETRY_INTERVAL) {
    return;
  }

  for (int i = 0; i < pendingReadingCount; i++) {
    if (!pendingReadings[i].isValid) continue;

    Serial.printf("📤 [%d/%d] Sending queued reading...\n", i + 1, pendingReadingCount);
    
    sendReadingToFirebase(pendingReadings[i].calibratedRaw,
                         pendingReadings[i].status,
                         pendingReadings[i].moistureRange);
    
    pendingReadings[i].isValid = false;
    
    for (int j = i; j < pendingReadingCount - 1; j++) {
      pendingReadings[j] = pendingReadings[j + 1];
    }
    pendingReadingCount--;
    
    lastProcessAttempt = millis();
    
    if (pendingReadingCount == 0) {
      Serial.println("✅ All queued readings synced");
    }
    break;
  }
}

// ===== WiFi Functions =====

void printWiFiInfo() {
  Serial.printf("   SSID: %s\n", WiFi.SSID().c_str());
  Serial.printf("   IP: %s\n", WiFi.localIP().toString().c_str());
  Serial.printf("   Signal: %d dBm\n", WiFi.RSSI());
}

void handleReconnectStateMachine() {
  if (reconnectState == RECONNECT_IDLE) return;
  
  unsigned long stateElapsed = millis() - reconnectStateStartTime;
  
  switch (reconnectState) {
    case RECONNECT_WIFI:
      if (WiFi.status() == WL_CONNECTED) {
        wifiConnected = true;
        Serial.println("✅ WiFi connected");
        printWiFiInfo();
        showWiFiConnected();
        reconnectState = RECONNECT_AUTH;
        reconnectStateStartTime = millis();
      } else if (stateElapsed > 10000) {
        Serial.println("⚠️ WiFi timeout, retrying...");
        showSystemMessage("Reconnecting...", "WiFi...");
        WiFi.reconnect();
        reconnectStateStartTime = millis();
      }
      break;
      
    case RECONNECT_AUTH:
      if (!app.ready() && stateElapsed < 15000) {
        app.loop();
        return;
      }
      if (app.ready()) {
        Serial.println("✅ Firebase authenticated");
        firebaseReady = true;
        showFirebaseConnected();
        reconnectState = RECONNECT_READY;
      } else {
        Serial.println("⚠️ Firebase auth timeout, retrying...");
        ssl_client.setInsecure();
        initializeApp(aClient, app, getAuth(user_auth), processFirebaseResult, "authTask");
        app.getApp<RealtimeDatabase>(Database);
        Database.url(FIREBASE_DATABASE_URL);
        app.getApp<Firestore::Documents>(Docs);
        reconnectStateStartTime = millis();
      }
      break;
      
    case RECONNECT_READY:
      reconnectState = RECONNECT_IDLE;
      Serial.println("✅ System ready!");
      break;
      
    default:
      reconnectState = RECONNECT_IDLE;
      break;
  }
}

void connectWiFi() {
  Serial.printf("🔌 Connecting to WiFi: %s\n", WIFI_SSID);
  showWiFiConnecting();
  
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 20) {
    delay(500);
    Serial.print(".");
    attempts++;
  }
  
  if (WiFi.status() == WL_CONNECTED) {
    wifiConnected = true;
    Serial.println("\n✅ WiFi connected!");
    printWiFiInfo();
    showWiFiConnected();
  } else {
    Serial.println("\n❌ WiFi connection failed!");
    showSystemMessage("WiFi Failed", "Check Credentials");
  }
}

void checkWiFiStatus() {
  unsigned long now = millis();
  if (now - lastWiFiCheck < WIFI_CHECK_INTERVAL) return;
  lastWiFiCheck = now;

  bool wasConnected = wifiConnected;

  if (WiFi.status() == WL_CONNECTED) {
    wifiConnected = true;
    
    if (!wasConnected) {
      Serial.println("✅ WiFi reconnected");
      printWiFiInfo();
      reconnectState = RECONNECT_AUTH;
      reconnectStateStartTime = millis();
    }
  } else {
    wifiConnected = false;
    if (wasConnected) {
      Serial.println("⚠️ WiFi disconnected - Reconnecting...");
      showSystemMessage("WiFi Lost", "Reconnecting...");
      WiFi.reconnect();
      reconnectState = RECONNECT_WIFI;
      reconnectStateStartTime = millis();
    }
  }
  
  handleReconnectStateMachine();
}

// ===== Setup =====

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("🌱 Copra Dryness Logistic Regression Model with Firebase");
  Serial.println("====================================================");
  Serial.println("📊 LOGISTIC REGRESSION CONFIGURATION:");
  Serial.printf("   Scaler Mean: %.6f\n", SCALER_MEAN);
  Serial.printf("   Scaler Std: %.6f\n", SCALER_STD);
  Serial.println("   Classes: Under Dried (>14%) | Perfectly Dried (~6%-13%) | Overdried (<6%)");
  Serial.println("====================================================");

  // Configure ADC
  analogReadResolution(12);        // 0–4095
  analogSetAttenuation(ADC_11db);  // 0–3.3V
  
  // Initialize LEDs
  pinMode(STATUS_LED, OUTPUT);
  digitalWrite(STATUS_LED, LOW);

  pinMode(BUTTON_PIN, INPUT_PULLUP);
  Serial.println("✅ Button initialized on GPIO 33");

  pinMode(LED_OVER_DRIED, OUTPUT);
  pinMode(LED_PERFECT, OUTPUT);
  pinMode(LED_UNDER_DRIED, OUTPUT);
  turnOffAllStatusLEDs();
  Serial.println("✅ Status LEDs initialized");
  Serial.println("   🔴 GPIO 25: Over Dried (< 6%)");
  Serial.println("   🟢 GPIO 26: Perfectly Dried (6%-13%)");
  Serial.println("   🟡 GPIO 27: Under Dried (> 14%)");

  // Initialize LCD
  initLCD();
  showInitializing();
  
  delay(2000);
  
  // Connect WiFi
  connectWiFi();
  
  // Initialize Firebase
  if (wifiConnected) {
    ssl_client.setInsecure();
    initializeApp(aClient, app, getAuth(user_auth), processFirebaseResult, "authTask");
    app.getApp<RealtimeDatabase>(Database);
    Database.url(FIREBASE_DATABASE_URL);
    app.getApp<Firestore::Documents>(Docs);
    
    reconnectState = RECONNECT_AUTH;
    reconnectStateStartTime = millis();
  }

  Serial.println("✅ Setup complete - entering main loop");
  Serial.println("🔘 Press button to send latest reading to Firestore");
  Serial.println("====================================================");
}

// ===== Main Loop =====

void loop() {
  // Check WiFi and Firebase status
  checkWiFiStatus();
  
  if (wifiConnected) {
    app.loop();
  }
  
  // Handle button press
  handleButton();
  updateLCDDisplay();
  processPendingReadings();

  // Read sensor at intervals
  unsigned long now = millis();
  if (now - lastSensorRead < SENSOR_READ_INTERVAL) {
    delay(10);
    return;
  }
  lastSensorRead = now;

  // --- Read raw analog value (0–4095) ---
  float sensorValue = analogRead(SENSOR_PIN);

  // --- Use Logistic Regression Model ---
  PredictionResult prediction = predictDryness(sensorValue);

  // Use actual raw sensor value
  int calibratedRaw = (int)sensorValue;

  // Only process if value changed
  if (sensorValue != lastSensorValue) {
    // Serial Monitor Output with probabilities
    Serial.print("Raw ADC: ");
    Serial.print(sensorValue);
    Serial.print(" | Scaled x: ");
    Serial.print(standardize(sensorValue), 6);
    Serial.println();
    Serial.print("P(Wet): ");
    Serial.print(prediction.pWet, 4);
    Serial.print(" | P(Dry): ");
    Serial.print(prediction.pDry, 4);
    Serial.print(" | P(Overdry): ");
    Serial.println(prediction.pOverdry, 4);
    Serial.print("Status: ");
    Serial.print(prediction.status);
    Serial.print(" | Moisture: ");
    Serial.println(prediction.moistureRange);
    Serial.println("-----------------------------");

    // Update latest reading
    updateLatestReading(calibratedRaw, prediction.moistureRange, prediction.status.c_str());
    lastMoistureRange = prediction.moistureRange;
    
    // Update status LEDs
    updateStatusLEDs(prediction.status.c_str());
    
    // Update LCD Display
    showReading(calibratedRaw, prediction.moistureRange, prediction.status.c_str());
    
    // Send to Firebase
    if (wifiConnected && firebaseReady && app.ready()) {
      sendReadingToFirebase(calibratedRaw, prediction.status.c_str(), prediction.moistureRange);
    } else {
      storePendingReading(calibratedRaw, prediction.moistureRange, prediction.status.c_str());
    }
    
    lastSensorValue = sensorValue;
  }

  // Update status LED indicator
  digitalWrite(STATUS_LED, wifiConnected && firebaseReady ? HIGH : LOW);
  
  delay(50);
}