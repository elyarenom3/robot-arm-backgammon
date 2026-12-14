// Vacuum controller for the backgammon robot's suction cup.
//
// Hardware (see hardware/wiring.md):
//   D5  -> logic-level MOSFET (IRLZ44N) low side of the 12 V diaphragm pump
//   D6  -> logic-level MOSFET driving a 12 V 3-way solenoid valve (vents the cup line)
//   A0  <- analog vacuum sensor, 0.5-4.5 V over -100..0 kPa (XGZP6847A-100KPGN class)
//   Flyback diodes across the pump and the valve. Common ground with the Nano.
//
// Serial protocol, 115200 baud, one command per line, one reply line per command:
//   G      grip: valve closed, pump on                 -> "ok"
//   D      drop: pump off, vent for T ms, close valve   -> "ok"
//   O      everything off                               -> "ok"
//   P1/P0  pump on/off                                  -> "ok"
//   V1/V0  valve vent/closed                            -> "ok"
//   R      read pressure                                -> "kPa=-41.3"
//   Tn     set vent time to n ms                        -> "ok"
//   Z      zero the sensor at the current reading       -> "ok"
//
// Safety: if the host goes quiet for WATCHDOG_MS while the pump runs, I switch it off.
// A pump running dry against a sealed cup for minutes gets hot and I'd rather not.

const uint8_t PIN_PUMP = 5;
const uint8_t PIN_VALVE = 6;
const uint8_t PIN_SENSOR = A0;
const unsigned long WATCHDOG_MS = 20000;

unsigned int ventMs = 150;
float zeroOffset = 0.0;
unsigned long lastCommand = 0;
char line[16];
uint8_t len = 0;

float readKpa() {
  long sum = 0;
  for (uint8_t i = 0; i < 8; i++) sum += analogRead(PIN_SENSOR);
  float volts = (sum / 8.0) * 5.0 / 1023.0;
  // 0.5 V = -100 kPa, 4.5 V = 0 kPa.
  float kpa = (volts - 4.5) * 25.0;
  return kpa - zeroOffset;
}

void pump(bool on) { digitalWrite(PIN_PUMP, on ? HIGH : LOW); }
void valve(bool vent) { digitalWrite(PIN_VALVE, vent ? HIGH : LOW); }

void handle(const char *cmd) {
  switch (cmd[0]) {
    case 'G': valve(false); pump(true); Serial.println("ok"); break;
    case 'D':
      pump(false); valve(true); delay(ventMs); valve(false);
      Serial.println("ok");
      break;
    case 'O': pump(false); valve(false); Serial.println("ok"); break;
    case 'P': pump(cmd[1] == '1'); Serial.println("ok"); break;
    case 'V': valve(cmd[1] == '1'); Serial.println("ok"); break;
    case 'R': Serial.print("kPa="); Serial.println(readKpa(), 1); break;
    case 'T': ventMs = constrain(atoi(cmd + 1), 20, 2000); Serial.println("ok"); break;
    case 'Z': zeroOffset += readKpa(); Serial.println("ok"); break;
    default: Serial.println("err"); break;
  }
}

void setup() {
  pinMode(PIN_PUMP, OUTPUT);
  pinMode(PIN_VALVE, OUTPUT);
  pump(false);
  valve(false);
  Serial.begin(115200);
  lastCommand = millis();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (len > 0) {
        line[len] = 0;
        handle(line);
        len = 0;
        lastCommand = millis();
      }
    } else if (len < sizeof(line) - 1) {
      line[len++] = c;
    }
  }
  if (digitalRead(PIN_PUMP) == HIGH && millis() - lastCommand > WATCHDOG_MS) {
    pump(false);
  }
}
