// 0: Python uses USB Serial. 1: Python uses Serial1, IDE monitors USB Serial (Mega).
#ifndef USE_SERIAL1
#define USE_SERIAL1 0
#endif

const unsigned long BAUD_RATE = 115200;

#if USE_SERIAL1
#define SPEECH_PORT Serial1
#else
#define SPEECH_PORT Serial
#endif

// Stream long UTF-8 lines in small pieces without a fixed maximum phrase length.
char chunk[49];
size_t used = 0;

void setup() {
  Serial.begin(BAUD_RATE);
#if USE_SERIAL1
  Serial1.begin(BAUD_RATE);
#endif
}

void loop() {
  while (SPEECH_PORT.available() > 0) {
    int value = SPEECH_PORT.read();
    if (value < 0) break;
    if (value == '\r') continue;
    if (value == '\n') {
      chunk[used] = '\0';
      Serial.println(chunk);
#if USE_SERIAL1
      Serial1.println(chunk);
#endif
      used = 0;
      continue;
    }

    if (used == sizeof(chunk) - 1) {
      Serial.write((const uint8_t *)chunk, used);
#if USE_SERIAL1
      Serial1.write((const uint8_t *)chunk, used);
#endif
      used = 0;
    }
    chunk[used++] = (char)value;
  }
}
