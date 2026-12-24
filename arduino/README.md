# Send speech to an Arduino

The [SpeechReceiver sketch](SpeechReceiver/SpeechReceiver.ino) uses the standard Arduino serial library. The Python application sends finalized text only. No credentials, network connection or extra Arduino libraries are needed at runtime.

## First use with one USB cable

1. Connect the Arduino with a USB data cable. In Arduino IDE, open `SpeechReceiver/SpeechReceiver.ino`. Select your board and its port. Install the board package if necessary during initial setup. Leave `USE_SERIAL1` at `0` and upload.
2. **Check the sketch first.** Open Arduino Serial Monitor at **115200 baud** with **Newline** as the line ending. Send `Hello, good morning.` and a second line. The board should print each line once. A blank display can mean the newline is missing.
3. **Close Serial Monitor and Serial Plotter** before running Python. Windows normally gives the port to one application at a time. [Arduino's port troubleshooting guide](https://support.arduino.cc/hc/en-us/articles/4401874331410--Error-avrdude-when-uploading) covers busy ports.
4. If upgrading an older copy, install the updated requirements once. Use the project's interpreter from the project root in Git Bash. For an environment that already has pySerial installed, skip the install command.

```bash
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe -m serial.tools.list_ports -v
./.venv/Scripts/python.exe main.py
```

5. Select **2** and choose the spoken language or press Enter for automatic selection. With `"serial_port": "auto"` the app selects a single identifiable Arduino and ignores Bluetooth and PCI interfaces for automatic selection. For multiple boards or a generic USB adapter such as a CH340, choose the listed number or type the COM name. At the prompt, `R` rescans and Enter skips forwarding. If no USB device is found, connect it and start a new recording. To specify the port, edit `serial_port` in the main `config.json` to match the Arduino IDE port, for example `"COM5"`. A fixed port bypasses identification, so verify it before dictating.
6. The app waits two seconds once when opening the port for boards that reset. Wait for **Listening**. Say “Hello, good morning.” Pause, then say “This is the second message.” Press Enter to finish. An example console session follows.

```text
Hello, good morning.
[Arduino] Hello, good morning.
This is the second message.
[Arduino] This is the second message.
```

The unprefixed lines are local Whisper results. The lines labeled `[Arduino]` are echoes read back from the board, so the Python console doubles as a serial monitor. Only the spoken text and a newline go out over USB. Saving the TXT includes each original phrase once. The port closes before the save prompt. Reopening the IDE monitor later cannot retrieve previous replies.

## Live Arduino IDE monitoring on a second port

For simultaneous IDE and Python output, use a board with a spare hardware UART such as a Mega 2560 and a USB-to-TTL serial adapter with **5 V compatible UART logic**. Check the [Mega pinout](https://docs.arduino.cc/resources/datasheets/A000067-datasheet.pdf#page=10) and the adapter ratings. Disconnect power before wiring. Leave adapter VCC disconnected and power the Mega through its USB cable.

| USB-to-TTL adapter | Mega 2560 |
| --- | --- |
| TX | D19 / RX1 |
| RX | D18 / TX1 |
| GND | GND |

1. Change `#define USE_SERIAL1 0` to `#define USE_SERIAL1 1` and upload using the Mega's USB port.
2. Open the IDE Serial Monitor on the Mega's USB port at 115200. In Python, choose the **adapter's COM port**. Use different COM ports for the two programs.
3. Select option 2 and dictate. The sketch reads `Serial1`, returns the echo to Python over `Serial1` and prints the same line on `Serial` for the IDE. On an Uno with only one hardware serial port, use the one-cable setup above.

## Protocol and failures

- Python uses UTF-8, 8 data bits, no parity, one stop bit, and a single LF byte (`\n`) after each nonempty finalized phrase. To change speed, update `baud_rate` in `config.json`, `BAUD_RATE` in the sketch and the monitor setting. Upload the updated sketch.
- The sketch drains available bytes without a blocking line read or delay. It streams long lines in 48-byte pieces, then finishes the line with `Serial.println()`. Python waits for the matching echo before sending another phrase. This keeps the messages ordered while the audio callback continues to capture sound.
- A pause or stop finalizes a phrase. The app sends each such event once. It never resends the whole transcript. Deliberately saying the same words twice yields two messages.
- A busy port, missing board or missing pySerial leaves local STT and TXT saving available. On a disconnect, incomplete write or wrong echo, the current phrase's delivery is uncertain. Python disables forwarding for that session to avoid duplicates. Reconnect, check the sketch and baud, then press Enter and select 2 again. Missed phrases remain in the local transcript and are never automatically replayed.
- To test without hardware, run `./.venv/Scripts/python.exe check_offline.py`. It uses a simulated microphone, real speech models and a pySerial loopback. This verifies Python framing and finalization without opening a physical COM port.
