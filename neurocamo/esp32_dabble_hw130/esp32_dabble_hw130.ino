// =================================================
// NeuroCamo 4WD Rover
// ESP32 DevKit V1 + HW-130 (L293D + 74HC595)
// Dabble Bluetooth GamePad + Serial Monitor Control
// =================================================

#define CUSTOM_SETTINGS
#define INCLUDE_GAMEPAD_MODULE
#include <DabbleESP32.h>

// HW-130 Shift Register Pins
const int MOTOR_LATCH  = 13;
const int MOTOR_CLK    = 14;
const int MOTOR_ENABLE = 27;
const int MOTOR_DATA   = 26;

// Individual Motor PWM Pins
const int PWM_M1 = 25;
const int PWM_M2 = 33;
const int PWM_M3 = 32;
const int PWM_M4 = 4;

// Motor Direction Bits (74HC595)
const byte M1_A = 2, M1_B = 3;
const byte M2_A = 1, M2_B = 4;
const byte M3_A = 5, M3_B = 7;
const byte M4_A = 0, M4_B = 6;

const int pwmPins[4] = { PWM_M1, PWM_M2, PWM_M3, PWM_M4 };
const byte motorA[4] = { M1_A, M2_A, M3_A, M4_A };
const byte motorB[4] = { M1_B, M2_B, M3_B, M4_B };

// Individual Motor Direction Correction (Right side M2 & M4 inverted for opposite mounting)
bool invertMotor[4] = { false, true, false, true };

// Global Motor Speed (0-255) — 255 = Max Speed (best for 5V power bank)
int driveSpeed = 255;

// Motor Direction: 1 = Forward, -1 = Backward, 0 = Stop
int motorDirection[4] = { 0, 0, 0, 0 };

byte latchState = 0;
bool dabbleActive = false;
unsigned long lastSerialCmdMs = 0;
bool serialDriving = false;

// =================================================
// UPDATE SHIFT REGISTER
// =================================================
void updateLatch() {
  digitalWrite(MOTOR_LATCH, LOW);
  shiftOut(MOTOR_DATA, MOTOR_CLK, MSBFIRST, latchState);
  digitalWrite(MOTOR_LATCH, HIGH);
}

// =================================================
// APPLY MOTOR SETTINGS
// =================================================
void applyMotors() {
  latchState = 0;

  for (int i = 0; i < 4; i++) {
    int dir = motorDirection[i];
    if (invertMotor[i]) {
      dir = -dir;
    }

    if (dir > 0) {
      bitSet(latchState, motorA[i]);
      bitClear(latchState, motorB[i]);
    } else if (dir < 0) {
      bitClear(latchState, motorA[i]);
      bitSet(latchState, motorB[i]);
    }
  }

  updateLatch();

  for (int i = 0; i < 4; i++) {
    if (motorDirection[i] == 0) {
      analogWrite(pwmPins[i], 0);
    } else {
      analogWrite(pwmPins[i], driveSpeed);
    }
  }
}

void stopAll() {
  for (int i = 0; i < 4; i++) motorDirection[i] = 0;
  applyMotors();
}

void forward() {
  motorDirection[0] = 1;  motorDirection[1] = 1;
  motorDirection[2] = 1;  motorDirection[3] = 1;
  applyMotors();
}

void backward() {
  motorDirection[0] = -1; motorDirection[1] = -1;
  motorDirection[2] = -1; motorDirection[3] = -1;
  applyMotors();
}

void left() {
  motorDirection[0] = -1; motorDirection[1] = 1;
  motorDirection[2] = -1; motorDirection[3] = 1;
  applyMotors();
}

void right() {
  motorDirection[0] = 1;  motorDirection[1] = -1;
  motorDirection[2] = 1;  motorDirection[3] = -1;
  applyMotors();
}

void setSpeed(int newSpeed) {
  if (newSpeed < 0 || newSpeed > 255) {
    Serial.println("Invalid speed! Enter 0-255.");
    return;
  }
  driveSpeed = newSpeed;
  applyMotors();
  Serial.print("Motor Speed Set To: ");
  Serial.println(driveSpeed);
}

void individualMotor(int motorNum, String direction) {
  if (motorNum < 1 || motorNum > 4) {
    Serial.println("Invalid motor number! Use 1-4.");
    return;
  }
  stopAll();
  int index = motorNum - 1;
  if (direction == "forward")       motorDirection[index] = 1;
  else if (direction == "backward") motorDirection[index] = -1;
  else if (direction == "stop")     motorDirection[index] = 0;
  else { Serial.println("Invalid motor direction!"); return; }

  applyMotors();
  Serial.print("Motor "); Serial.print(motorNum);
  Serial.print(" : "); Serial.println(direction);
}

void invertDirection(int motorNum, String setting) {
  if (motorNum < 1 || motorNum > 4) {
    Serial.println("Invalid motor number!");
    return;
  }
  int index = motorNum - 1;
  if (setting == "on")       invertMotor[index] = true;
  else if (setting == "off") invertMotor[index] = false;
  else { Serial.println("Use ON or OFF."); return; }

  applyMotors();
  Serial.print("Motor "); Serial.print(motorNum);
  Serial.print(" inversion: "); Serial.println(setting);
}

void showStatus() {
  Serial.println("\n========== MOTOR STATUS ==========");
  Serial.print("Global Speed: "); Serial.println(driveSpeed);
  for (int i = 0; i < 4; i++) {
    Serial.print("Motor "); Serial.print(i + 1);
    Serial.print(" | Direction: ");
    if (motorDirection[i] == 1)       Serial.print("Forward");
    else if (motorDirection[i] == -1) Serial.print("Backward");
    else                              Serial.print("Stopped");
    Serial.print(" | Inverted: ");
    Serial.println(invertMotor[i] ? "YES" : "NO");
  }
  Serial.println("==================================");
}

void showHelp() {
  Serial.println("\n======= NEUROCAMO 4WD ROVER =======");
  Serial.println("Dabble BT Name  : NeuroCamo-Rover");
  Serial.println("speed 255       - Set speed (0-255)");
  Serial.println("forward / f     - Move forward");
  Serial.println("backward / b    - Move backward");
  Serial.println("left / l        - Turn left");
  Serial.println("right / r       - Turn right");
  Serial.println("stop / s        - Stop all motors");
  Serial.println("motor 1 forward - Test single motor");
  Serial.println("invert 2 on/off - Reverse motor dir");
  Serial.println("status / help   - Show info");
  Serial.println("===================================");
}

void processCommand(String command) {
  command.trim();
  command.toLowerCase();
  if (command.length() == 0) return;

  dabbleActive = false; // Serial command takes priority until Dabble button is pressed

  if (command.startsWith("speed ")) {
    setSpeed(command.substring(6).toInt());
  } else if (command == "forward" || command == "f") {
    serialDriving = true;
    lastSerialCmdMs = millis();
    forward(); Serial.println("Moving Forward");
  } else if (command == "backward" || command == "b") {
    serialDriving = true;
    lastSerialCmdMs = millis();
    backward(); Serial.println("Moving Backward");
  } else if (command == "left" || command == "l") {
    serialDriving = true;
    lastSerialCmdMs = millis();
    left(); Serial.println("Turning Left");
  } else if (command == "right" || command == "r") {
    serialDriving = true;
    lastSerialCmdMs = millis();
    right(); Serial.println("Turning Right");
  } else if (command == "stop" || command == "s") {
    serialDriving = false;
    stopAll(); Serial.println("All Motors Stopped");
  } else if (command.startsWith("motor ")) {
    int motorNum;
    char direction[16];
    if (sscanf(command.c_str(), "motor %d %15s", &motorNum, direction) == 2) {
      individualMotor(motorNum, String(direction));
    } else {
      Serial.println("Example: motor 1 forward");
    }
  } else if (command.startsWith("invert ")) {
    int motorNum;
    char setting[8];
    if (sscanf(command.c_str(), "invert %d %7s", &motorNum, setting) == 2) {
      invertDirection(motorNum, String(setting));
    } else {
      Serial.println("Example: invert 2 on");
    }
  } else if (command == "status") {
    showStatus();
  } else if (command == "help") {
    showHelp();
  } else {
    Serial.println("Unknown Command! Type help.");
  }
}

// =================================================
// SETUP
// =================================================
void setup() {
  Serial.begin(115200);
  Serial.setTimeout(100);

  // Disable motor outputs during initialization
  pinMode(MOTOR_ENABLE, OUTPUT);
  digitalWrite(MOTOR_ENABLE, HIGH);

  pinMode(MOTOR_LATCH, OUTPUT);
  pinMode(MOTOR_CLK, OUTPUT);
  pinMode(MOTOR_DATA, OUTPUT);

  for (int i = 0; i < 4; i++) {
    pinMode(pwmPins[i], OUTPUT);
    analogWrite(pwmPins[i], 0);
  }

  latchState = 0;
  updateLatch();

  // Enable motor driver outputs
  digitalWrite(MOTOR_ENABLE, LOW);
  stopAll();

  // Start Dabble Bluetooth
  Dabble.begin("NeuroCamo-Rover");

  Serial.println("\nNeuroCamo 4WD Rover Initialized!");
  Serial.println("Dabble Bluetooth + Serial Monitor Ready (Speed = 255).");
  showHelp();
}

// =================================================
// MAIN LOOP
// =================================================
void loop() {
  // 1) Process Serial Monitor commands
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    processCommand(command);
  }

  // Serial drive watchdog (stop motors if heartbeat stops > 400 ms)
  if (serialDriving && millis() - lastSerialCmdMs > 400) {
    stopAll();
    serialDriving = false;
  }

  // 2) Process Dabble Bluetooth GamePad
  Dabble.processInput();

  if (GamePad.isTrianglePressed()) {
    driveSpeed = 255; // Max Speed
  } else if (GamePad.isCirclePressed()) {
    driveSpeed = 200; // Medium Speed
  } else if (GamePad.isCrossPressed()) {
    driveSpeed = 150; // Slow Speed
  }

  if (GamePad.isSquarePressed()) {
    dabbleActive = false;
    stopAll();
  } else if (GamePad.isUpPressed()) {
    dabbleActive = true;
    forward();
  } else if (GamePad.isDownPressed()) {
    dabbleActive = true;
    backward();
  } else if (GamePad.isLeftPressed()) {
    dabbleActive = true;
    left();
  } else if (GamePad.isRightPressed()) {
    dabbleActive = true;
    right();
  } else if (dabbleActive) {
    // Only auto-stop when releasing a Dabble button (doesn't interrupt Serial commands)
    dabbleActive = false;
    stopAll();
  }
}
