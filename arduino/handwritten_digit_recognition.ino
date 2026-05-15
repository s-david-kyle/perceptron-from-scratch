#include <TensorFlowLite.h>
#include "mnist_model_quant.h"

#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include <TinyMLShield.h>

// Camera frame (TinyML Shield QCIF grayscale)
const int inWidth  = 176;
const int inHeight = 144;

// Model input frame (matches Keras mirror): 
const int outSize   = 28;
const int cropSize  = 24;

byte    rawImage[inWidth * inHeight];
uint8_t cropped[cropSize * cropSize];           
uint8_t downsampledImage[outSize * outSize];    

// Increase if AllocateTensors fails
constexpr int kArenaSize = 100 * 1024;
static uint8_t tensor_arena[kArenaSize];

// TFLite Micro globals
static tflite::AllOpsResolver resolver;
static tflite::MicroErrorReporter micro_error_reporter;
static tflite::ErrorReporter* error_reporter = &micro_error_reporter;
static const tflite::Model* model = tflite::GetModel(mnist_model_quant);
static tflite::MicroInterpreter interpreter(
    model, resolver, tensor_arena, kArenaSize, error_reporter);

TfLiteTensor* input_tensor  = nullptr;
// Two heads (two outputs)
TfLiteTensor* output = nullptr;  

bool readShieldButton();
bool prevButtonState = false;

// Simple serial command
bool commandRecv = false;
bool captureFlag = false;
String command;

void setup() {
  Serial.begin(115200);
  while (!Serial) {}
  Serial.println("Serial initialized");

  initializeShield();

  if (!Camera.begin(QCIF, GRAYSCALE, 1, OV7675)) {
    Serial.println("Failed to initialize camera");
    while (1) {}
  }
  Serial.println("Camera ready. Press button or send 'capture'.");

  if (interpreter.AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors failed (try larger kArenaSize).");
    while (1) {}
  }

  input_tensor   = interpreter.input(0);
  output  = interpreter.output(0);  

  pinMode(LEDB, OUTPUT);

  // Log shapes & quant for sanity
  Serial.print("Input dims: ");
  for (int i = 0; i < input_tensor->dims->size; ++i) {
    Serial.print(input_tensor->dims->data[i]);
    if (i < input_tensor->dims->size - 1) Serial.print("x");
  }
  Serial.println();
  Serial.print("Input quant: scale=");
  Serial.print(input_tensor->params.scale, 7);
  Serial.print(" zp=");
  Serial.println(input_tensor->params.zero_point);

  Serial.print("Output[0] quant: scale=");
  Serial.print(output->params.scale, 7);
  Serial.print(" zp=");
  Serial.println(output->params.zero_point);

}

void loop() {
  // Serial commands
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      commandRecv = true;
      command.toLowerCase();
    } else {
      command.concat(c);
    }
  }

  if (commandRecv) {
    commandRecv = false;
    if (command == "capture" || command == "c") {
      captureFlag = true;
      Serial.println("Serial: capture requested");
    }
    command = ""; // clear buffer
  }

  // Button edge
  bool curr = readShieldButton();
  if (!prevButtonState && curr) {
    captureFlag = true;
    Serial.println("Button pressed. Capturing...");
  }
  prevButtonState = curr;

  if (!captureFlag) return;
  captureFlag = false;

  // 1) Capture frame
  Camera.readFrame(rawImage);

  // 1a) Adaptive threshold on raw frame for bbox
  uint8_t minRaw = 255, maxRaw = 0;
  for (int i = 0; i < inWidth * inHeight; ++i) {
    uint8_t v = rawImage[i];
    if (v < minRaw) minRaw = v;
    if (v > maxRaw) maxRaw = v;
  }
  uint8_t thrRaw = minRaw + (uint8_t)((maxRaw - minRaw) * 0.30f);

  // Send RAW 176x144 frame for Python viewer
  Serial.print("FRAME_RAW ");
  Serial.print(inWidth);
  Serial.print(" ");
  Serial.println(inHeight);
  Serial.write(rawImage, inWidth * inHeight);

  // 2) Find bbox using adaptive threshold
  int xmin = inWidth, xmax = 0, ymin = inHeight, ymax = 0;
  for (int y = 0; y < inHeight; y++) {
    for (int x = 0; x < inWidth; x++) {
      uint8_t v = rawImage[y * inWidth + x];
      if (v <= thrRaw) {
        if (x < xmin) xmin = x;
        if (x > xmax) xmax = x;
        if (y < ymin) ymin = y;
        if (y > ymax) ymax = y;
      }
    }
  }

  if (xmin >= xmax || ymin >= ymax) {
    memset(downsampledImage, 0, outSize * outSize);
    Serial.println("No digit detected.");
    return;
  }

  // 2b) PAD the bounding box to zoom less (more margin around the digit)
  const int pad = 6;  // tune 4–8
  xmin = max(0, xmin - pad);
  xmax = min(inWidth  - 1, xmax + pad);
  ymin = max(0, ymin - pad);
  ymax = min(inHeight - 1, ymax + pad);

  // 3) Bilinear resize bbox -> cropSize x cropSize; invert to make digit bright
  int boxW = xmax - xmin + 1;
  int boxH = ymax - ymin + 1;
  for (int y = 0; y < cropSize; y++) {
    for (int x = 0; x < cropSize; x++) {
      float gx = xmin + (float(x) / cropSize) * boxW;
      float gy = ymin + (float(y) / cropSize) * boxH;

      int gxi = (int)gx;
      int gyi = (int)gy;
      if (gxi < 0) gxi = 0;
      if (gyi < 0) gyi = 0;
      if (gxi > inWidth - 2)  gxi = inWidth - 2;
      if (gyi > inHeight - 2) gyi = inHeight - 2;

      float cfx = gx - gxi;
      float cfy = gy - gyi;

      int idx00 = gyi * inWidth + gxi;
      int idx10 = gyi * inWidth + (gxi + 1);
      int idx01 = (gyi + 1) * inWidth + gxi;
      int idx11 = (gyi + 1) * inWidth + (gxi + 1);

      float v00 = rawImage[idx00];
      float v10 = rawImage[idx10];
      float v01 = rawImage[idx01];
      float v11 = rawImage[idx11];

      float top    = v00 + (v10 - v00) * cfx;
      float bottom = v01 + (v11 - v01) * cfx;
      float value  = top + (bottom - top) * cfy;

      // invert: make dark strokes bright
      cropped[y * cropSize + x] = 255 - (uint8_t)value;
    }
  }

  // 4) Center cropSize x cropSize into 36x36 (zero background)
  memset(downsampledImage, 0, outSize * outSize);
  const int off = (outSize - cropSize) / 2; // = 3 if cropSize=30
  for (int y = 0; y < cropSize; y++) {
    for (int x = 0; x < cropSize; x++) {
      downsampledImage[(y + off) * outSize + (x + off)] =
          cropped[y * cropSize + x];
    }
  }

  // 5) Contrast normalization with dynamic background suppression
  const int Npix = outSize * outSize;

  uint8_t minP = 255, maxP = 0;
  bool foundNonZero = false;
  for (int i = 0; i < Npix; i++) {
    uint8_t v = downsampledImage[i];
    if (v == 0) continue;   // ignore pure border/background
    foundNonZero = true;
    if (v < minP) minP = v;
    if (v > maxP) maxP = v;
  }

  // Fallback if everything was zero (should not happen often)
  if (!foundNonZero) {
    minP = 0;
    maxP = 255;
  } else if (maxP == minP) {
    maxP = minP + 1;
  }

  // dynamic "background" cutoff within the non-zero range
  uint8_t thrLocal = minP + (uint8_t)((maxP - minP) * 0.50f);  // 0.45–0.6 is reasonable

  for (int i = 0; i < Npix; i++) {
    uint8_t v = downsampledImage[i];

    if (v <= thrLocal) {
      // Everything below threshold -> pure black
      v = 0;
    } else {
      // map [thrLocal, maxP] -> [180, 255] to keep strokes bright
      uint16_t num = (uint16_t)(v - thrLocal) * 75;    // 75 = 255 - 180
      uint16_t den = (uint16_t)(maxP - thrLocal);
      uint8_t extra = (uint8_t)(num / den);
      v = (uint8_t)(180 + extra);                       // 180–255
    }

    downsampledImage[i] = v;
  }

  // 6) Quantize and fill input
  const float in_scale = input_tensor->params.scale;
  const int   in_zp    = input_tensor->params.zero_point;

  const int N = outSize * outSize; // 1296
  for (int i = 0; i < N; i++) {
    float f = (float)downsampledImage[i] / 255.0f;   // [0,1]
    int32_t q = (int32_t)lrintf(f / in_scale) + in_zp;
    if (q < -128) q = -128;
    if (q > 127)  q = 127;
    input_tensor->data.int8[i] = (int8_t)q;
  }

  // 7) Stream processed 36x36 image for Python viewer
  Serial.print("FRAME_PROC ");
  Serial.print(outSize);
  Serial.print(" ");
  Serial.println(outSize);
  Serial.write(downsampledImage, outSize * outSize);

  // Run inference
  if (interpreter.Invoke() != kTfLiteOk) {
    Serial.println("Invoke failed");
    return;
  } else {
    Serial.println("Invoke succeeded");
  }

  // Parse output (global `output`)
  float out_scale = output->params.scale;
  int out_zero_point = output->params.zero_point;

  int8_t max_val = -128;
  int predicted = -1;

  for (int i = 0; i < 10; i++) {
    int8_t raw = output->data.int8[i];
    float score = out_scale * (raw - out_zero_point);

    if (raw > max_val) {
      max_val = raw;
      predicted = i;
    }
  }

  Serial.print("Predicted digit: ");
  Serial.println(predicted);

  // Blink LED 'bestDigit' times
  for (uint8_t i = 0; i < predicted; i++) {
    digitalWrite(LEDB, HIGH);
    delay(300);
    digitalWrite(LEDB, LOW);
    delay(300);
  }
  digitalWrite(LEDB, HIGH);

} 
