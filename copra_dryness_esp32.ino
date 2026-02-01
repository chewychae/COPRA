#include <Arduino.h>
#include <math.h>

// ==============================================
// Engr. Jamie Eduardo Rosal, MSCpE
// ==============================================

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

// ================================
// ESP32 ADC Pin
// ================================
#define SENSOR_PIN 35   // GPIO 35 (ADC1_CH7)

// ================================
// StandardScaler
// ================================
float standardize(float rawValue) {
  return (rawValue - SCALER_MEAN) / SCALER_STD;
}

// ================================
// Logistic Regression Prediction
// ================================
int predictDryness(float rawSensorValue) {

  float x = standardize(rawSensorValue);

  float expWet     = exp(B0_WET      + B1_WET      * x);
  float expDry     = exp(B0_DRY      + B1_DRY      * x);
  float expOverdry = exp(B0_OVERDRY  + B1_OVERDRY  * x);

  float denom = expWet + expDry + expOverdry;

  float pWet     = expWet     / denom;
  float pDry     = expDry     / denom;
  float pOverdry = expOverdry / denom;

  Serial.print("Scaled x: ");
  Serial.println(x, 6);

  Serial.print("P(Wet): ");
  Serial.print(pWet, 4);
  Serial.print(" | P(Dry): ");
  Serial.print(pDry, 4);
  Serial.print(" | P(Overdry): ");
  Serial.println(pOverdry, 4);

  if (pWet > pDry && pWet > pOverdry) return 0;
  else if (pDry > pWet && pDry > pOverdry) return 1;
  else return 2;
}

// ================================
// Setup
// ================================
void setup() {
  Serial.begin(115200);
  delay(1000);

  analogReadResolution(12);        // 0–4095
  analogSetAttenuation(ADC_11db);  // 0–3.3V

  pinMode(SENSOR_PIN, INPUT);

  Serial.println("ESP32 Copra Dryness Logistic Model");
  Serial.println("Sensor pin: GPIO 35");
}

// ================================
// Loop
// ================================
void loop() {

  float sensorValue = analogRead(SENSOR_PIN);

  int result = predictDryness(sensorValue);

  Serial.print("Raw ADC: ");
  Serial.print(sensorValue);
  Serial.print(" --> Class: ");

  if (result == 0) Serial.println("WET");
  else if (result == 1) Serial.println("DRY");
  else Serial.println("OVERDRY");

  Serial.println("-----------------------------");
  delay(2000);
}
