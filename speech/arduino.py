"""One local serial connection per recording. No speech models or networking here."""
import time
from contextlib import contextmanager


def choose_port(preference, enumerate_ports):
    """Never guess that an arbitrary serial adapter is an Arduino."""
    while True:
        ports = sorted(enumerate_ports(), key=lambda p: p.device)
        devices = {p.device.upper(): p for p in ports}
        if preference.upper() in devices:
            return devices[preference.upper()].device
        if preference.lower() != "auto":
            print(f"Configured port {preference} is unavailable.")
        elif not ports:
            print("No COM ports found. Continuing without Arduino.")
            return None
        else:
            # Windows also lists Bluetooth and management interfaces.
            candidates = [p for p in ports if not p.hwid.upper().startswith(("BTHENUM", "PCI\\"))]
            if not candidates:
                print("Only Bluetooth or PCI ports found. Continuing without Arduino.")
                return None
            if len(candidates) == 1:
                port = candidates[0]
                if port.vid in (0x2341, 0x2A03) or "arduino" in port.description.lower():
                    return port.device

        for index, port in enumerate(ports, 1):
            print(f"[{index}] {port.device}  {port.description}")
        choice = input("Arduino port (number or COM name, R to rescan, Enter to skip): ").strip().upper()
        if not choice:
            return None
        if choice == "R":
            continue
        if choice in devices:
            return devices[choice].device
        if choice.isdecimal() and 1 <= int(choice) <= len(ports):
            return ports[int(choice) - 1].device
        print("Choose a listed port.")


def encode_line(text):
    # A single finalized utterance must occupy exactly one UTF-8 line.
    line = " ".join(text.splitlines()).strip()
    return (line + "\n").encode("utf-8") if line else b""


class ArduinoLink:
    def __init__(self, port):
        self.port = port
        self.failed = False

    def send(self, text):
        """Called by the recognition worker, never by the microphone callback."""
        if self.failed:
            return False
        data = encode_line(text)
        if not data:
            return False
        try:
            # Allow for both directions at 8N1, even at a slower configured baud.
            timeout = 1.0 + 20 * (len(data) + 1) / self.port.baudrate
            self.port.write_timeout = timeout
            self.port.timeout = timeout
            if self.port.write(data) != len(data):
                raise IOError("incomplete serial write")
            # Arduino println ends with CRLF. A plain LF is also valid for loopback tests.
            reply = self.port.read_until(b"\n", size=len(data) + 1)
            if reply not in (data, data[:-1] + b"\r\n"):
                raise IOError("missing or incorrect echo. Check the sketch and baud rate")
        except (OSError, ValueError) as exc:
            # A timed-out write may already have reached the board. Never replay it.
            self.failed = True
            print(f"Serial delivery unconfirmed on {self.port.port}. {exc}. "
                  "Continuing locally. Reconnect and select 2 to try again.", flush=True)
            return False
        print("[Arduino] " + reply.decode("utf-8").rstrip("\r\n"), flush=True)
        return True


@contextmanager
def serial_session(settings):
    """Open only for STT. Serial setup failures leave dictation available."""
    if settings.serial_port.lower() == "off":
        yield None
        return

    port = None
    link = None
    try:
        try:
            import serial
            from serial.tools.list_ports import comports

            device = choose_port(settings.serial_port, comports)
            if device:
                print(f"Opening {device} at {settings.baud_rate} baud...", flush=True)
                port = serial.Serial(device, settings.baud_rate, timeout=1, write_timeout=1)
                # Opening USB serial resets many Arduino boards. Wait once per session.
                time.sleep(2)
                port.reset_input_buffer()
                link = ArduinoLink(port)
        except ImportError:
            print("Install pyserial from requirements.txt for Arduino output. Continuing locally.")
        except (OSError, ValueError) as exc:
            print(f"Serial unavailable. {exc}. Close Serial Monitor and check the USB cable. "
                  "Continuing locally.")
        yield link
    finally:
        if port is not None:
            try:
                port.close()
            except OSError as exc:
                print(f"Error closing serial port. {exc}")
