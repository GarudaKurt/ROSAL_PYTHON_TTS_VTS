"""Serial tests use in-memory ports and a simulated microphone only."""
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import serial
import sounddevice as sd

from speech import stt
from speech.arduino import ArduinoLink, choose_port, serial_session
from speech.settings import Settings


def device(name, label="USB Serial", vid=None, hwid="USB"):
    return SimpleNamespace(device=name, description=label, vid=vid, hwid=hwid)


class ArduinoTests(unittest.TestCase):
    def setUp(self):
        self.log = io.StringIO()
        capture = redirect_stdout(self.log)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)
        self.uno = device("COM4", "Arduino Uno", 0x2341)
        self.adapter = device("COM5")
        self.port = Mock(port="COM4", baudrate=115200)
        self.port.write.side_effect = len

    def test_config(self):
        self.assertEqual(Settings().baud_rate, 115200)
        for options in ({"serial_port": "socket://remote"}, {"baud_rate": 0}, {"baud_rate": True}):
            with self.assertRaises(ValueError):
                Settings(**options)

    def test_port_detection(self):
        other = [device("COM3", hwid="PCI\\VEN_8086"), device("COM8", hwid="BTHENUM")]
        self.assertIsNone(choose_port("auto", lambda: []))
        self.assertIsNone(choose_port("auto", lambda: other))
        self.assertEqual(choose_port("auto", lambda: other + [self.uno]), "COM4")
        self.assertEqual(choose_port("com5", lambda: [self.uno, self.adapter]), "COM5")

    def test_prompt_and_rescan(self):
        scan = Mock(side_effect=[[self.adapter], [self.adapter], [self.uno, self.adapter]])
        with patch("builtins.input", side_effect=["invalid", "R", "2"]):
            self.assertEqual(choose_port("auto", scan), "COM5")
        with patch("builtins.input", return_value=""):
            self.assertIsNone(choose_port("COM7", lambda: [self.adapter]))

    def test_no_serial_when_disabled(self):
        with patch("serial.tools.list_ports.comports") as scan, serial_session(Settings(serial_port="off")) as link:
            self.assertIsNone(link)
            scan.assert_not_called()

    def test_busy_port_keeps_local_dictation_available(self):
        with patch("serial.tools.list_ports.comports", return_value=[self.uno]), \
                patch("serial.Serial", side_effect=serial.SerialException("busy")), \
                serial_session(Settings()) as link:
            self.assertIsNone(link)
        self.assertIn("busy", self.log.getvalue())

    def test_release_on_model_error(self):
        with patch("serial.tools.list_ports.comports", return_value=[self.uno]), \
                patch("serial.Serial", return_value=self.port) as open_port, \
                patch("speech.arduino.time.sleep"), self.assertRaises(FileNotFoundError):
            with serial_session(Settings(baud_rate=9600)):
                raise FileNotFoundError("missing model")
        open_port.assert_called_once_with("COM4", 9600, timeout=1, write_timeout=1)
        self.port.close.assert_called_once()

    def test_wire_format_and_actual_echo(self):
        link = ArduinoLink(self.port)
        self.port.read_until.return_value = "Café 世界\r\n".encode()
        self.assertFalse(link.send(" \n"))
        self.assertTrue(link.send(" Café\r\n世界 "))
        self.port.write.assert_called_once_with("Café 世界\n".encode())
        self.assertIn("[Arduino] Café 世界", self.log.getvalue())

    def test_no_retries_after_uncertain_delivery(self):
        for reply in (b"", b"Bad reply\r\n", b"partial", serial.SerialException("removed")):
            with self.subTest(reply=reply):
                self.port.reset_mock()
                self.port.read_until.side_effect = [reply]
                link = ArduinoLink(self.port)
                self.assertFalse(link.send("hello"))
                self.assertFalse(link.send("next"))
                self.port.write.assert_called_once_with(b"hello\n")

    def test_disconnect_keeps_remaining_transcript(self):
        self.port.write.side_effect = serial.SerialException("disconnected")
        link = ArduinoLink(self.port)
        with patch.object(stt, "load_model"), patch.object(stt, "phrases", return_value=range(3)), \
                patch.object(stt, "transcribe", side_effect=["One.", "", "Two."]), \
                patch.object(sd, "query_devices", return_value={"name": "test", "default_samplerate": 16000}), \
                patch.object(sd, "InputStream"):
            transcript = stt.record(Settings(), lambda *_: None, on_final=link.send)
        self.assertEqual(transcript, "One.\nTwo.")
        self.assertEqual(self.port.write.call_args_list, [call(b"One.\n")])
        self.assertIn("Continuing locally", self.log.getvalue())

    def test_consecutive_long_lines(self):
        with serial.serial_for_url("loop://", baudrate=115200) as port:
            link = ArduinoLink(port)
            for line in ("Hello, good morning.", "héllo " * 160, "Again.", "Again."):
                self.assertTrue(link.send(line))
                self.assertEqual(port.in_waiting, 0)
