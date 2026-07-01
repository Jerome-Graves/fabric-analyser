#include <Arduino.h>
#include <TMCStepper.h>
#include <LittleFS.h>

constexpr const char* DEVICE_ID  = "ICEGIMBAL";
constexpr const char* FW_VERSION = "1.3-pico2-motion";

#define TMC_SERIAL Serial1
constexpr uint32_t UART_BAUD = 115200;
constexpr float R_SENSE = 0.11f;

TMC2209Stepper drvYaw(&TMC_SERIAL, R_SENSE, 1);
TMC2209Stepper drvPitch(&TMC_SERIAL, R_SENSE, 0);
TMC2209Stepper drvRoll(&TMC_SERIAL, R_SENSE, 2);

constexpr int STEP_YAW   = 4;
constexpr int DIR_YAW    = 5;
constexpr int STEP_PITCH = 12;
constexpr int DIR_PITCH  = 13;
constexpr int STEP_ROLL  = 8;
constexpr int DIR_ROLL   = 9;
constexpr int LIGHT_PWM_PIN = 14;
constexpr uint32_t LIGHT_PWM_FREQ = 20000;
constexpr int LIGHT_PWM_BITS = 12;
constexpr int ADC_PITCH = 26;
constexpr int ADC_ROLL  = 27;

constexpr int MICROSTEPS_YAW   = 4;
constexpr int MICROSTEPS_PITCH = 32;
constexpr int MICROSTEPS_ROLL  = 32;
constexpr int RUN_YAW_mA    = 75;
constexpr int HOLD_YAW_mA   = 5;
constexpr int RUN_PITCH_mA  = 500;
constexpr int HOLD_PITCH_mA = 300;
constexpr int RUN_ROLL_mA   = 400;
constexpr int HOLD_ROLL_mA  = 100;

constexpr uint32_t STEP_PULSE_US = 3;
constexpr uint32_t DEFAULT_STEP_PERIOD_PITCH_US = 1000;
constexpr uint32_t DEFAULT_STEP_PERIOD_ROLL_US  = 1000;
constexpr uint32_t DEFAULT_STEP_PERIOD_YAW_US   = 800;
constexpr uint32_t DEFAULT_CREEP_PERIOD_PITCH_US = 2200;
constexpr uint32_t DEFAULT_CREEP_PERIOD_ROLL_US  = 2200;
constexpr float DEFAULT_APPROACH_WINDOW_PITCH_DEG = 2.5f;
constexpr float DEFAULT_APPROACH_WINDOW_ROLL_DEG  = 2.5f;

constexpr float START_PITCH_ABS = 90.0f;
constexpr float START_ROLL_ABS  = 180.0f;
constexpr float LIMIT_MIN = -45.0f;
constexpr float LIMIT_MAX =  45.0f;
constexpr bool INVERT_PITCH = false;
constexpr bool INVERT_ROLL  = true;
constexpr bool INVERT_YAW   = false;
constexpr float DEFAULT_YAW_STEPS_PER_OUTPUT_REV = 100000.0f;

constexpr int   AVG_SAMPLES  = 128;
constexpr float EMA_ALPHA    = 0.1f;
constexpr float ANGLE_TOL    = 1.5f;
constexpr int   STABLE_READS = 5;
constexpr uint32_t MOVE_TIMEOUT_MS = 20000;
constexpr uint32_t TRACE_INTERVAL_MS = 8;

static const char* CAL_FILE = "/machine_cal.txt";

struct AxisMotionProfile {
  uint32_t fastPeriodUs;
  uint32_t creepPeriodUs;
  float approachWindowDeg;
};

float zeroPitchAbs = START_PITCH_ABS;
float zeroRollAbs  = START_ROLL_ABS;
bool pitchZeroValid = true;
bool rollZeroValid  = true;
float g_lightPct = 0.0f;

// EMA filter state for pitch and roll ADC (-1 = uninitialised)
float g_ema_pitch = -1.0f;
float g_ema_roll  = -1.0f;

// Yaw fix:
// - yawCmdDeg is the logical absolute command and can be unbounded
// - yawWrappedDeg is the physical equivalent orientation in [0, 360)
float yawCmdDeg     = 0.0f;
float yawWrappedDeg = 0.0f;

float yawStepsPerOutputRev = DEFAULT_YAW_STEPS_PER_OUTPUT_REV;
int yawDirectionSign = 1;
uint32_t stepPeriodYawUs   = DEFAULT_STEP_PERIOD_YAW_US;
AxisMotionProfile pitchMotion = {DEFAULT_STEP_PERIOD_PITCH_US, DEFAULT_CREEP_PERIOD_PITCH_US, DEFAULT_APPROACH_WINDOW_PITCH_DEG};
AxisMotionProfile rollMotion  = {DEFAULT_STEP_PERIOD_ROLL_US,  DEFAULT_CREEP_PERIOD_ROLL_US,  DEFAULT_APPROACH_WINDOW_ROLL_DEG};
bool fsReady = false;
bool fsFormatted = false;

static inline void stepPulsePin(int pin, uint32_t period_us) {
  digitalWrite(pin, HIGH);
  delayMicroseconds(STEP_PULSE_US);
  digitalWrite(pin, LOW);
  delayMicroseconds(period_us);
}

static float norm360(float d) {
  while (d < 0.0f) d += 360.0f;
  while (d >= 360.0f) d -= 360.0f;
  return d;
}

static float shortestErr(float target, float cur) {
  float e = target - cur;
  while (e <= -180.0f) e += 360.0f;
  while (e > 180.0f) e -= 360.0f;
  return e;
}

static uint16_t readADCavg(int pin) {
  uint32_t sum = 0;
  for (int i = 0; i < AVG_SAMPLES; i++) sum += analogRead(pin);
  return uint16_t(sum / AVG_SAMPLES);
}

static float readAbsDeg(int pin) { return norm360(readADCavg(pin) * (360.0f / 4096.0f)); }
static float absToRel(float zeroAbs, float curAbs) { return shortestErr(curAbs, zeroAbs) * -1.0f; }

static float readAbsDegFiltered(int pin, float& ema) {
  float raw = norm360(readADCavg(pin) * (360.0f / 4096.0f));
  if (ema < 0.0f) { ema = raw; return raw; }
  float delta = raw - ema;
  while (delta >  180.0f) delta -= 360.0f;
  while (delta < -180.0f) delta += 360.0f;
  ema = norm360(ema + EMA_ALPHA * delta);
  return ema;
}

static float& _emaForPin(int pin) {
  return (pin == ADC_PITCH) ? g_ema_pitch : g_ema_roll;
}

static float currentPitchRel() { return -absToRel(zeroPitchAbs, readAbsDegFiltered(ADC_PITCH, g_ema_pitch)); }
static float currentRollRel()  { return -absToRel(zeroRollAbs,  readAbsDegFiltered(ADC_ROLL,  g_ema_roll)); }
static float currentYawRel()   { return yawCmdDeg; }
static float currentYawWrapped() { return yawWrappedDeg; }

static void lightSetPercent(float percent) {
  percent = constrain(percent, 0.0f, 100.0f);
  g_lightPct = percent;
  int maxDuty = (1 << LIGHT_PWM_BITS) - 1;
  analogWrite(LIGHT_PWM_PIN, lroundf((percent * maxDuty) / 100.0f));
}

static void initDriver(TMC2209Stepper &d, int microsteps, int run_mA, int hold_mA) {
  d.begin();
  d.pdn_disable(true);
  d.I_scale_analog(false);
  d.intpol(true);
  d.toff(4);
  d.microsteps(microsteps);
  d.rms_current(run_mA);
  uint8_t irun = d.irun();
  uint8_t ihold = min((uint8_t)31, (uint8_t)lround(irun * (float(hold_mA) / run_mA)));
  d.ihold(ihold);
  d.irun(irun);
  d.iholddelay(10);
}

static uint32_t chooseStepPeriod(const AxisMotionProfile& profile, float absErr) {
  if (absErr <= profile.approachWindowDeg) return profile.creepPeriodUs;
  return profile.fastPeriodUs;
}

static int chooseChunk(float absErr, float approachWindowDeg) {
  if (absErr < 0.6f) return 1;
  if (absErr < 1.0f) return 2;
  if (absErr < 1.6f) return 3;
  if (absErr < approachWindowDeg) return 5;
  if (absErr < (approachWindowDeg + 4.0f)) return 12;
  return 32;
}

static void emitTraceLine(uint32_t tMs, float measuredRelDeg, float errorDeg, uint32_t usedPeriodUs) {
  Serial.print("TRACE "); Serial.print((unsigned long)tMs);
  Serial.print(" "); Serial.print(measuredRelDeg, 4);
  Serial.print(" "); Serial.print(errorDeg, 4);
  Serial.print(" "); Serial.println((unsigned long)usedPeriodUs);
}

static bool moveToRelPRProfile(int stepPin, int dirPin, int adcPin, float zeroAbs, bool zeroValid, float targetRel, bool invertDir, const AxisMotionProfile& profile, bool emitTrace) {
  if (!zeroValid) return false;
  targetRel = constrain(targetRel, LIMIT_MIN, LIMIT_MAX);
  uint32_t startMs = millis();
  uint32_t lastTraceMs = 0;
  int stable = 0;

  while (millis() - startMs < MOVE_TIMEOUT_MS) {
    float curRel = -absToRel(zeroAbs, readAbsDegFiltered(adcPin, _emaForPin(adcPin)));
    float err = targetRel - curRel;
    float aerr = fabsf(err);
    uint32_t usedPeriod = chooseStepPeriod(profile, aerr);

    if (emitTrace) {
      uint32_t now = millis();
      if (lastTraceMs == 0 || (now - lastTraceMs) >= TRACE_INTERVAL_MS || aerr <= ANGLE_TOL) {
        emitTraceLine(now - startMs, curRel, err, usedPeriod);
        lastTraceMs = now;
      }
    }

    if (aerr <= ANGLE_TOL) {
      if (++stable >= STABLE_READS) {
        if (emitTrace) emitTraceLine(millis() - startMs, curRel, err, usedPeriod);
        return true;
      }
      delay(5);
      continue;
    }

    stable = 0;

    digitalWrite(dirPin, ((err > 0.0f) ^ invertDir));
    delayMicroseconds(50);
    int chunk = chooseChunk(aerr, profile.approachWindowDeg);
    for (int i = 0; i < chunk; i++) stepPulsePin(stepPin, usedPeriod);
  }

  if (emitTrace) {
    float curRel = -absToRel(zeroAbs, readAbsDegFiltered(adcPin, _emaForPin(adcPin)));
    float err = targetRel - curRel;
    emitTraceLine(millis() - startMs, curRel, err, chooseStepPeriod(profile, fabsf(err)));
  }
  return false;
}

static long yawDegToPulses(float deg) {
  float signedDeg = deg * float(yawDirectionSign < 0 ? -1 : 1);
  return lround((signedDeg / 360.0f) * yawStepsPerOutputRev);
}

static void yawMoveToDeg(float targetDeg) {
  float targetWrapped = norm360(targetDeg);
  float deltaDeg = shortestErr(targetWrapped, yawWrappedDeg);

  long pulses = yawDegToPulses(deltaDeg);
  if (pulses != 0) {
    digitalWrite(DIR_YAW, ((pulses >= 0) ^ INVERT_YAW));
    delayMicroseconds(50);
    for (long i = 0; i < labs(pulses); i++) {
      stepPulsePin(STEP_YAW, stepPeriodYawUs);
    }
  }

  yawWrappedDeg = norm360(yawWrappedDeg + deltaDeg);
  yawCmdDeg = targetDeg;
}

static void yawZeroHere() {
  yawCmdDeg = 0.0f;
  yawWrappedDeg = 0.0f;
}

static bool parseKeyValueLine(const String& line, String& key, String& value) {
  int eq = line.indexOf('=');
  if (eq <= 0) return false;
  key = line.substring(0, eq);
  value = line.substring(eq + 1);
  key.trim();
  value.trim();
  return key.length() > 0;
}

static bool saveSettings() {
  if (!fsReady) return false;
  File f = LittleFS.open(CAL_FILE, "w");
  if (!f) return false;
  f.printf("pzero=%.6f\n", zeroPitchAbs);
  f.printf("rzero=%.6f\n", zeroRollAbs);
  f.printf("yspr=%.6f\n", yawStepsPerOutputRev);
  f.printf("pspd=%lu\n", (unsigned long)pitchMotion.fastPeriodUs);
  f.printf("rspd=%lu\n", (unsigned long)rollMotion.fastPeriodUs);
  f.printf("yspd=%lu\n", (unsigned long)stepPeriodYawUs);
  f.printf("ydir=%d\n", yawDirectionSign < 0 ? -1 : 1);
  f.printf("pcrp=%lu\n", (unsigned long)pitchMotion.creepPeriodUs);
  f.printf("rcrp=%lu\n", (unsigned long)rollMotion.creepPeriodUs);
  f.printf("papw=%.4f\n", pitchMotion.approachWindowDeg);
  f.printf("rapw=%.4f\n", rollMotion.approachWindowDeg);
  f.close();
  return true;
}

static void loadSettings() {
  zeroPitchAbs = START_PITCH_ABS;
  zeroRollAbs = START_ROLL_ABS;
  yawStepsPerOutputRev = DEFAULT_YAW_STEPS_PER_OUTPUT_REV;
  stepPeriodYawUs = DEFAULT_STEP_PERIOD_YAW_US;
  yawDirectionSign = 1;
  pitchMotion.fastPeriodUs = DEFAULT_STEP_PERIOD_PITCH_US;
  pitchMotion.creepPeriodUs = DEFAULT_CREEP_PERIOD_PITCH_US;
  pitchMotion.approachWindowDeg = DEFAULT_APPROACH_WINDOW_PITCH_DEG;
  rollMotion.fastPeriodUs = DEFAULT_STEP_PERIOD_ROLL_US;
  rollMotion.creepPeriodUs = DEFAULT_CREEP_PERIOD_ROLL_US;
  rollMotion.approachWindowDeg = DEFAULT_APPROACH_WINDOW_ROLL_DEG;

  if (!fsReady || !LittleFS.exists(CAL_FILE)) {
    pitchZeroValid = true;
    rollZeroValid = true;
    return;
  }

  File f = LittleFS.open(CAL_FILE, "r");
  if (!f) {
    pitchZeroValid = true;
    rollZeroValid = true;
    return;
  }

  while (f.available()) {
    String line = f.readStringUntil('\n');
    line.trim();
    if (!line.length()) continue;
    String key, value;
    if (!parseKeyValueLine(line, key, value)) continue;

    if (key.equalsIgnoreCase("pzero")) zeroPitchAbs = norm360(value.toFloat());
    else if (key.equalsIgnoreCase("rzero")) zeroRollAbs = norm360(value.toFloat());
    else if (key.equalsIgnoreCase("yspr")) yawStepsPerOutputRev = max(1.0f, value.toFloat());
    else if (key.equalsIgnoreCase("pspd")) pitchMotion.fastPeriodUs = (uint32_t)constrain(value.toInt(), 100, 10000);
    else if (key.equalsIgnoreCase("rspd")) rollMotion.fastPeriodUs = (uint32_t)constrain(value.toInt(), 100, 10000);
    else if (key.equalsIgnoreCase("yspd")) stepPeriodYawUs = (uint32_t)constrain(value.toInt(), 100, 10000);
    else if (key.equalsIgnoreCase("ydir")) yawDirectionSign = (value.toInt() < 0) ? -1 : 1;
    else if (key.equalsIgnoreCase("pcrp")) pitchMotion.creepPeriodUs = (uint32_t)constrain(value.toInt(), 100, 20000);
    else if (key.equalsIgnoreCase("rcrp")) rollMotion.creepPeriodUs = (uint32_t)constrain(value.toInt(), 100, 20000);
    else if (key.equalsIgnoreCase("papw")) pitchMotion.approachWindowDeg = constrain(value.toFloat(), 0.1f, 20.0f);
    else if (key.equalsIgnoreCase("rapw")) rollMotion.approachWindowDeg = constrain(value.toFloat(), 0.1f, 20.0f);
  }
  f.close();

  pitchZeroValid = true;
  rollZeroValid = true;
}

static void printStatus() {
  Serial.print("OK STATUS P "); Serial.print(currentPitchRel(), 2);
  Serial.print(" R "); Serial.print(currentRollRel(), 2);
  Serial.print(" Y "); Serial.print(currentYawRel(), 2);
  Serial.print(" L "); Serial.println(g_lightPct, 2);
}

static void printStatusRaw() {
  Serial.print("OK STATUSRAW P "); Serial.print(currentPitchRel(), 2);
  Serial.print(" R "); Serial.print(currentRollRel(), 2);
  Serial.print(" Y "); Serial.print(currentYawRel(), 2);
  Serial.print(" YW "); Serial.print(currentYawWrapped(), 2);
  Serial.print(" L "); Serial.print(g_lightPct, 2);
  Serial.print(" PA "); Serial.print(readAbsDegFiltered(ADC_PITCH, _emaForPin(ADC_PITCH)), 3);
  Serial.print(" RA "); Serial.print(readAbsDegFiltered(ADC_ROLL, _emaForPin(ADC_ROLL)), 3);
  Serial.print(" YSPR "); Serial.print(yawStepsPerOutputRev, 3);
  Serial.print(" SP "); Serial.print((float)pitchMotion.fastPeriodUs, 3);
  Serial.print(" SR "); Serial.print((float)rollMotion.fastPeriodUs, 3);
  Serial.print(" SY "); Serial.println((float)stepPeriodYawUs, 3);
}

static void printMotionCfg() {
  Serial.print("OK MOTIONCFG PP "); Serial.print((unsigned long)pitchMotion.fastPeriodUs);
  Serial.print(" PC "); Serial.print((unsigned long)pitchMotion.creepPeriodUs);
  Serial.print(" PA "); Serial.print(pitchMotion.approachWindowDeg, 3);
  Serial.print(" RP "); Serial.print((unsigned long)rollMotion.fastPeriodUs);
  Serial.print(" RC "); Serial.print((unsigned long)rollMotion.creepPeriodUs);
  Serial.print(" RA "); Serial.print(rollMotion.approachWindowDeg, 3);
  Serial.print(" YP "); Serial.print((unsigned long)stepPeriodYawUs);
  Serial.print(" YDIR "); Serial.print(yawDirectionSign < 0 ? -1 : 1);
  Serial.print(" YSPR "); Serial.println(yawStepsPerOutputRev, 3);
}

static void printFsInfo() {
  Serial.print("OK FS READY "); Serial.print(fsReady ? 1 : 0);
  Serial.print(" FORMATTED "); Serial.print(fsFormatted ? 1 : 0);
  Serial.print(" FILE "); Serial.println((fsReady && LittleFS.exists(CAL_FILE)) ? 1 : 0);
}

static void printMoveOk() {
  Serial.print("OK M P "); Serial.print(currentPitchRel(), 2);
  Serial.print(" R "); Serial.print(currentRollRel(), 2);
  Serial.print(" Y "); Serial.println(currentYawRel(), 2);
}

static void printErr(const char* msg) { Serial.print("ERR "); Serial.println(msg); }

static void handleHello(const String& cmd) {
  String token = "";
  int sp = cmd.indexOf(' ');
  if (sp >= 0 && sp + 1 < (int)cmd.length()) token = cmd.substring(sp + 1);
  token.trim();
  Serial.print("OK "); Serial.print(DEVICE_ID); Serial.print(" "); Serial.print(FW_VERSION);
  if (token.length()) { Serial.print(" "); Serial.print(token); }
  Serial.println();
}

static String readLine() {
  static String s;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      String out = s;
      s = "";
      out.trim();
      return out;
    }
    if (c != '\r') s += c;
  }
  return "";
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  pinMode(STEP_YAW, OUTPUT); pinMode(DIR_YAW, OUTPUT);
  pinMode(STEP_PITCH, OUTPUT); pinMode(DIR_PITCH, OUTPUT);
  pinMode(STEP_ROLL, OUTPUT); pinMode(DIR_ROLL, OUTPUT);
  pinMode(LIGHT_PWM_PIN, OUTPUT);
  analogWriteFreq(LIGHT_PWM_FREQ);
  analogWriteResolution(LIGHT_PWM_BITS);

  fsReady = LittleFS.begin();
  if (!fsReady) {
    if (LittleFS.format()) {
      fsFormatted = true;
      fsReady = LittleFS.begin();
    }
  }

  TMC_SERIAL.begin(UART_BAUD);
  initDriver(drvYaw, MICROSTEPS_YAW, RUN_YAW_mA, HOLD_YAW_mA);
  initDriver(drvPitch, MICROSTEPS_PITCH, RUN_PITCH_mA, HOLD_PITCH_mA);
  initDriver(drvRoll, MICROSTEPS_ROLL, RUN_ROLL_mA, HOLD_ROLL_mA);
  loadSettings();

  moveToRelPRProfile(STEP_PITCH, DIR_PITCH, ADC_PITCH, zeroPitchAbs, pitchZeroValid, 0.0f, INVERT_PITCH, pitchMotion, false);
  moveToRelPRProfile(STEP_ROLL, DIR_ROLL, ADC_ROLL, zeroRollAbs, rollZeroValid, 0.0f, INVERT_ROLL, rollMotion, false);
  yawZeroHere();
  lightSetPercent(0.0f);
}

void loop() {
  String cmd = readLine();
  if (!cmd.length()) return;

  if (cmd.startsWith("HELLO") || cmd.startsWith("hello")) { handleHello(cmd); return; }
  if (cmd.equalsIgnoreCase("PING")) { Serial.println("PONG"); return; }
  if (cmd.equalsIgnoreCase("ID")) { Serial.print(DEVICE_ID); Serial.print(" "); Serial.println(FW_VERSION); return; }
  if (cmd.equalsIgnoreCase("STATUS")) { printStatus(); return; }
  if (cmd.equalsIgnoreCase("STATUSRAW")) { printStatusRaw(); return; }
  if (cmd.equalsIgnoreCase("MOTIONCFG")) { printMotionCfg(); return; }
  if (cmd.equalsIgnoreCase("FSINFO")) { printFsInfo(); return; }

  if (cmd.equalsIgnoreCase("SAVE")) {
    if (saveSettings()) Serial.println("OK SAVE");
    else printErr("SAVE_FAILED");
    return;
  }

  float v;
  char axis;

  if (sscanf(cmd.c_str(), "L %f", &v) == 1) {
    lightSetPercent(v);
    Serial.print("OK L ");
    Serial.println(g_lightPct, 2);
    return;
  }

  if (cmd.equalsIgnoreCase("YZERO")) {
    yawZeroHere();
    Serial.println("OK Y 0.00");
    return;
  }

  if (cmd.equalsIgnoreCase("PZEROHERE")) {
    zeroPitchAbs = readAbsDegFiltered(ADC_PITCH, _emaForPin(ADC_PITCH));
    pitchZeroValid = true;
    if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
    Serial.print("OK CAL PZERO "); Serial.println(zeroPitchAbs, 4);
    return;
  }

  if (cmd.equalsIgnoreCase("RZEROHERE")) {
    zeroRollAbs = readAbsDegFiltered(ADC_ROLL, _emaForPin(ADC_ROLL));
    rollZeroValid = true;
    if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
    Serial.print("OK CAL RZERO "); Serial.println(zeroRollAbs, 4);
    return;
  }

  if (cmd.equalsIgnoreCase("ADCRAW")) {
    Serial.print("OK ADCRAW P "); Serial.print(readADCavg(ADC_PITCH));
    Serial.print(" R "); Serial.println(readADCavg(ADC_ROLL));
    return;
  }

  if (cmd.equalsIgnoreCase("HOME")) {
    bool okP = moveToRelPRProfile(STEP_PITCH, DIR_PITCH, ADC_PITCH, zeroPitchAbs, pitchZeroValid, 0.0f, INVERT_PITCH, pitchMotion, false);
    bool okR = moveToRelPRProfile(STEP_ROLL, DIR_ROLL, ADC_ROLL, zeroRollAbs, rollZeroValid, 0.0f, INVERT_ROLL, rollMotion, false);
    yawMoveToDeg(0.0f);
    if (okP && okR) printMoveOk(); else printErr("HOME_FAILED");
    return;
  }

  float p, r, y;
  if (sscanf(cmd.c_str(), "M %f %f %f", &p, &r, &y) == 3) {
    bool okP = moveToRelPRProfile(STEP_PITCH, DIR_PITCH, ADC_PITCH, zeroPitchAbs, pitchZeroValid, p, INVERT_PITCH, pitchMotion, false);
    bool okR = moveToRelPRProfile(STEP_ROLL, DIR_ROLL, ADC_ROLL, zeroRollAbs, rollZeroValid, r, INVERT_ROLL, rollMotion, false);
    yawMoveToDeg(y);
    if (okP && okR) printMoveOk(); else printErr("MOVE_FAILED");
    return;
  }

  if (sscanf(cmd.c_str(), "TRACE %c %f", &axis, &v) == 2) {
    axis = toupper(axis);
    if (axis == 'P') {
      Serial.print("OK TRACE_BEGIN P TARGET "); Serial.println(v, 3);
      bool ok = moveToRelPRProfile(STEP_PITCH, DIR_PITCH, ADC_PITCH, zeroPitchAbs, pitchZeroValid, v, INVERT_PITCH, pitchMotion, true);
      Serial.print(ok ? "OK TRACE_END P FINAL " : "ERR TRACE_FAILED P FINAL ");
      Serial.println(currentPitchRel(), 4);
      return;
    }
    if (axis == 'R') {
      Serial.print("OK TRACE_BEGIN R TARGET "); Serial.println(v, 3);
      bool ok = moveToRelPRProfile(STEP_ROLL, DIR_ROLL, ADC_ROLL, zeroRollAbs, rollZeroValid, v, INVERT_ROLL, rollMotion, true);
      Serial.print(ok ? "OK TRACE_END R FINAL " : "ERR TRACE_FAILED R FINAL ");
      Serial.println(currentRollRel(), 4);
      return;
    }
    printErr("TRACE_AXIS");
    return;
  }

  if (sscanf(cmd.c_str(), "SPD %c %f", &axis, &v) == 2) {
    axis = toupper(axis);
    uint32_t us = (uint32_t)constrain(lroundf(v), 100, 10000);
    if (axis == 'P') {
      pitchMotion.fastPeriodUs = us;
      if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
      Serial.print("OK SPD P "); Serial.println((float)pitchMotion.fastPeriodUs, 3);
      return;
    }
    if (axis == 'R') {
      rollMotion.fastPeriodUs = us;
      if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
      Serial.print("OK SPD R "); Serial.println((float)rollMotion.fastPeriodUs, 3);
      return;
    }
    if (axis == 'Y') {
      stepPeriodYawUs = us;
      if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
      Serial.print("OK SPD Y "); Serial.println((float)stepPeriodYawUs, 3);
      return;
    }
    printErr("SPD_AXIS");
    return;
  }

  if (sscanf(cmd.c_str(), "CRP %c %f", &axis, &v) == 2) {
    axis = toupper(axis);
    uint32_t us = (uint32_t)constrain(lroundf(v), 100, 20000);
    if (axis == 'P') {
      pitchMotion.creepPeriodUs = us;
      if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
      Serial.print("OK CRP P "); Serial.println((float)pitchMotion.creepPeriodUs, 3);
      return;
    }
    if (axis == 'R') {
      rollMotion.creepPeriodUs = us;
      if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
      Serial.print("OK CRP R "); Serial.println((float)rollMotion.creepPeriodUs, 3);
      return;
    }
    printErr("CRP_AXIS");
    return;
  }

  if (sscanf(cmd.c_str(), "APW %c %f", &axis, &v) == 2) {
    axis = toupper(axis);
    float deg = constrain(v, 0.1f, 20.0f);
    if (axis == 'P') {
      pitchMotion.approachWindowDeg = deg;
      if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
      Serial.print("OK APW P "); Serial.println(pitchMotion.approachWindowDeg, 3);
      return;
    }
    if (axis == 'R') {
      rollMotion.approachWindowDeg = deg;
      if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
      Serial.print("OK APW R "); Serial.println(rollMotion.approachWindowDeg, 3);
      return;
    }
    printErr("APW_AXIS");
    return;
  }

  char key[16];
  if (sscanf(cmd.c_str(), "CAL %15s %f", key, &v) == 2) {
    String k = String(key);
    k.toUpperCase();

    if (k == "PZERO") {
      zeroPitchAbs = norm360(v);
      pitchZeroValid = true;
      if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
      Serial.print("OK CAL PZERO "); Serial.println(zeroPitchAbs, 4);
      return;
    }
    if (k == "RZERO") {
      zeroRollAbs = norm360(v);
      rollZeroValid = true;
      if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
      Serial.print("OK CAL RZERO "); Serial.println(zeroRollAbs, 4);
      return;
    }
    if (k == "YSPR") {
      yawStepsPerOutputRev = max(1.0f, v);
      if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
      Serial.print("OK CAL YSPR "); Serial.println(yawStepsPerOutputRev, 4);
      return;
    }
    if (k == "YDIR") {
      yawDirectionSign = (v < 0.0f) ? -1 : 1;
      if (!saveSettings()) { printErr("SAVE_FAILED"); return; }
      Serial.print("OK CAL YDIR "); Serial.println(yawDirectionSign);
      return;
    }
    printErr("CAL_KEY");
    return;
  }

  if (sscanf(cmd.c_str(), "%c %f", &axis, &v) == 2) {
    axis = toupper(axis);

    if (axis == 'P') {
      bool ok = moveToRelPRProfile(STEP_PITCH, DIR_PITCH, ADC_PITCH, zeroPitchAbs, pitchZeroValid, v, INVERT_PITCH, pitchMotion, false);
      if (ok) { Serial.print("OK P "); Serial.println(currentPitchRel(), 2); } else printErr("P_FAILED");
      return;
    }

    if (axis == 'R') {
      bool ok = moveToRelPRProfile(STEP_ROLL, DIR_ROLL, ADC_ROLL, zeroRollAbs, rollZeroValid, v, INVERT_ROLL, rollMotion, false);
      if (ok) { Serial.print("OK R "); Serial.println(currentRollRel(), 2); } else printErr("R_FAILED");
      return;
    }

    if (axis == 'Y') {
      yawMoveToDeg(v);
      Serial.print("OK Y "); Serial.println(currentYawRel(), 2);
      return;
    }
  }

  printErr("UNKNOWN_CMD");
}