from __future__ import annotations
"""
QCoDeS driver for Tektronix RSA6120A (RSA6100A series) real‑time spectrum analyzer via VISA.

Features
- Spectrum controls: center/span, RBW (auto/manual), VBW, points (801..10401)
- Spectrum trace acquisition (binary little‑endian float32)
- DPX controls (center/span, dwell, plot mode)
- DPX data acquisition:
  * DPX traces (AVG/MIN/MAX/MATH, RESULTS:TRACEx)
  * DPX bitmap (float32 for Opt.200, uint16 otherwise), reshaped to 2D array
  * DPXogram line (spectrogram line) via FETCH:SGRAM?
- Convenience helpers: single sweep, frequency axis for current span/center,
  DPX amplitude/frequency axes computed from instrument settings

Notes
- Requires pyvisa backend (e.g. @py) and QCoDeS >= 0.34. Tested against RSA6100A manual.
- For LAN use VISA resource like: TCPIP0::192.168.0.50::inst0::INSTR
- Binary reads use the underlying PyVISA Resource to leverage query_binary_values.
"""

from typing import List, Tuple, Optional
import numpy as np

from qcodes.instrument.visa import VisaInstrument
from qcodes.utils import validators as vals


# ------------------------------
# Utility mappers
# ------------------------------
_POINTS_ENUM = {
    801: "P801",
    2401: "P2401",
    4001: "P4001",
    8001: "P8001",
    10401: "P10401",
}


def _points_token_to_int(token: str) -> int:
    token = token.strip().upper()
    for k, v in _POINTS_ENUM.items():
        if token == v or token == v + "\n":
            return k
    # sometimes the instrument returns just the number
    try:
        return int(token)
    except Exception:
        raise ValueError(f"Unrecognized points token: {token!r}")


class Tektronix_RSA6120A(VisaInstrument):
    """QCoDeS driver for Tektronix RSA6120A / RSA6100A series.

    Parameters created (subset):
      - center (Hz)            : SENSE:SPECTRUM:FREQUENCY:CENTER
      - span (Hz)              : SENSE:SPECTRUM:FREQUENCY:SPAN
      - rbw_auto (bool)        : SENSE:SPECTRUM:BANDWIDTH:RESOLUTION:AUTO
      - rbw (Hz)               : SENSE:SPECTRUM:BANDWIDTH:RESOLUTION
      - vbw (Hz)               : SENSE:SPECTRUM:BANDWIDTH:VIDEO
      - vbw_state (bool)       : SENSE:SPECTRUM:BANDWIDTH:VIDEO:STATE
      - points (int enum)      : SENSE:SPECTRUM:POINTS:COUNT
      - dpx_center/span (Hz)   : SENSE:DPX:FREQUENCY:CENTER / :SPAN
      - dpx_dwell (s)          : SENSE:DPX:DWELL (per segment)
      - dpx_plot               : SENSE:DPX:PLOT
      - power_unit             : UNIT:POWER (dBm|W|V) affects various queries

    Methods (high‑level):
      - single_sweep()
      - get_spectrum_trace(trace=1) -> np.ndarray
      - get_freq_axis(N=None) -> np.ndarray
      - get_dpx_trace(kind='AVER'|'MAX'|'MIN'|'MATH'|'RESULTS1'..'RESULTS5')
      - get_dpx_bitmap() -> (bitmap: np.ndarray, shape: (rows, cols))
      - get_dpx_axes() -> (freq_axis: np.ndarray, amp_axis_dBm: np.ndarray)
      - get_spectrogram_line() -> np.ndarray
    """

    def __init__(self, name: str, address: str, **kwargs):
        super().__init__(name, address, terminator="\n", **kwargs)

        # VISA tweaks for robust binary transfers
        try:
            self.visa_handle.chunk_size = max(getattr(self.visa_handle, "chunk_size", 20_000_000), 20_000_000)
        except Exception:
            pass
        try:
            # ms
            self.visa_handle.timeout = max(getattr(self.visa_handle, "timeout", 5000), 10000)
        except Exception:
            pass

        # --- Spectrum controls
        self.add_parameter(
            "center",
            label="Center frequency",
            unit="Hz",
            get_cmd="SENSE:SPECTRUM:FREQUENCY:CENTER?",
            set_cmd="SENSE:SPECTRUM:FREQUENCY:CENTER {}",
            get_parser=float,
            vals=vals.Numbers(0, 14e9),
        )

        self.add_parameter(
            "span",
            label="Span",
            unit="Hz",
            get_cmd="SENSE:SPECTRUM:FREQUENCY:SPAN?",
            set_cmd="SENSE:SPECTRUM:FREQUENCY:SPAN {}",
            get_parser=float,
            vals=vals.Numbers(10, 14e9),
        )

        self.add_parameter(
            "rbw_auto",
            label="RBW Auto",
            get_cmd="SENSE:SPECTRUM:BANDWIDTH:RESOLUTION:AUTO?",
            set_cmd=lambda v: self.write(f"SENSE:SPECTRUM:BANDWIDTH:RESOLUTION:AUTO {'ON' if v else 'OFF'}"),
            val_mapping={True: "1", False: "0"},
        )

        self.add_parameter(
            "rbw",
            label="Resolution bandwidth",
            unit="Hz",
            get_cmd="SENSE:SPECTRUM:BANDWIDTH:RESOLUTION?",
            set_cmd="SENSE:SPECTRUM:BANDWIDTH:RESOLUTION {}",
            get_parser=float,
            vals=vals.Numbers(1.0, 60e6),
        )

        self.add_parameter(
            "vbw",
            label="Video bandwidth",
            unit="Hz",
            get_cmd="SENSE:SPECTRUM:BANDWIDTH:VIDEO?",
            set_cmd="SENSE:SPECTRUM:BANDWIDTH:VIDEO {}",
            get_parser=float,
        )

        self.add_parameter(
            "vbw_state",
            label="VBW enable",
            get_cmd="SENSE:SPECTRUM:BANDWIDTH:VIDEO:STATE?",
            set_cmd=lambda v: self.write(f"SENSE:SPECTRUM:BANDWIDTH:VIDEO:STATE {'ON' if v else 'OFF'}"),
            val_mapping={True: "1", False: "0"},
        )

        self.add_parameter(
            "points",
            label="Spectrum points",
            unit="",
            get_cmd=lambda: _points_token_to_int(self.ask("SENSE:SPECTRUM:POINTS:COUNT?")),
            set_cmd=self._set_points,
            vals=vals.Enum(*_POINTS_ENUM.keys()),
        )

        # --- DPX basic controls
        self.add_parameter(
            "dpx_center",
            label="DPX center frequency",
            unit="Hz",
            get_cmd="SENSE:DPX:FREQUENCY:CENTER?",
            set_cmd="SENSE:DPX:FREQUENCY:CENTER {}",
            get_parser=float,
        )

        self.add_parameter(
            "dpx_span",
            label="DPX span",
            unit="Hz",
            get_cmd="SENSE:DPX:FREQUENCY:SPAN?",
            set_cmd="SENSE:DPX:FREQUENCY:SPAN {}",
            get_parser=float,
        )

        self.add_parameter(
            "dpx_dwell",
            label="DPX dwell per segment",
            unit="s",
            get_cmd="SENSE:DPX:DWELL?",
            set_cmd="SENSE:DPX:DWELL {}",
            get_parser=float,
        )

        self.add_parameter(
            "dpx_plot",
            label="DPX plot mode",
            get_cmd="SENSE:DPX:PLOT?",
            set_cmd="SENSE:DPX:PLOT {}",
            vals=vals.Enum("DGRAM", "SPLIT", "SPECTRUM", "ZSPAN", "FREQUENCY", "PHASE",
                           "DGRam", "SPECtrum", "ZSPan", "FREQuency", "PHASe"),
        )

        self.add_parameter(
            "power_unit",
            label="Power unit",
            get_cmd="UNIT:POWER?",
            set_cmd="UNIT:POWER {}",
            vals=vals.Enum("DBM", "W", "V"),
        )

    # ------------------------------
    # Internal helpers
    # ------------------------------
    def _set_points(self, n: int) -> None:
        token = _POINTS_ENUM.get(int(n))
        if token is None:
            raise ValueError(f"Unsupported points count: {n}. Choose from {sorted(_POINTS_ENUM)}")
        self.write(f"SENSE:SPECTRUM:POINTS:COUNT {token}")

    def _opc(self) -> None:
        """Wait for operations to complete."""
        _ = self.ask("*OPC?")

    # ------------------------------
    # Acquisition helpers
    # ------------------------------
    def single_sweep(self) -> None:
        """Perform a single acquisition (stop continuous, trigger a sweep, wait OPC)."""
        self.write("INIT:CONT OFF")
        self.write("INIT:IMM")
        self._opc()

    # ------------------------------
    # Spectrum data
    # ------------------------------
    def get_spectrum_trace(self, trace: int = 1) -> np.ndarray:
        """Return spectrum trace N (1..5) as 1D float32 array in dBm.
        Uses FETCh:SPECtrum:TRACe<x>?.
        """
        if trace not in (1, 2, 3, 4, 5):
            raise ValueError("trace must be 1..5")
        cmd = f"FETCh:SPECtrum:TRACe{trace}?"
        data = self.visa_handle.query_binary_values(cmd, datatype='f', is_big_endian=False)
        return np.array(data, dtype=np.float32)

    def get_freq_axis(self, N: Optional[int] = None) -> np.ndarray:
        """Compute frequency axis (Hz) based on current center/span and number of points.
        If N is None, deduce from last spectrum points setting.
        """
        if N is None:
            try:
                N = int(self.points())
            except Exception:
                # fall back to 2401 if unknown
                N = 2401
        f0 = float(self.center())
        sp = float(self.span())
        # inclusive endpoints per RSA manual traces
        return np.linspace(f0 - sp / 2.0, f0 + sp / 2.0, int(N), dtype=np.float64)

    # ------------------------------
    # DPX data
    # ------------------------------
    def _has_opt_200(self) -> bool:
        try:
            opts = self.ask("SYST:OPT?")
            return "200" in opts
        except Exception:
            return False

    def get_dpx_trace(self, kind: str = "AVER") -> np.ndarray:
        """Return a DPX trace as 1D float32 array in dBm.

        kind options:
          - 'AVER'  -> FETCh:DPX:TRACe:AVERage?
          - 'MAX'   -> FETCh:DPX:TRACe:MAXimum?
          - 'MIN'   -> FETCh:DPX:TRACe:MINimum?
          - 'MATH'  -> FETCh:DPX:TRACe:MATH?
          - 'RESULTS1'..'RESULTS5' -> FETCh:DPX:RESults:TRACe<x>?
        """
        k = kind.strip().upper()
        if k.startswith("RESULTS"):
            idx = k.replace("RESULTS", "").strip()
            if idx not in {"1", "2", "3", "4", "5", "6", "7"}:
                raise ValueError("RESULTS index must be 1..7")
            cmd = f"FETCh:DPX:RESults:TRACe{idx}?"
        elif k in {"AVER", "AVG", "AVERAGE"}:
            cmd = "FETCh:DPX:TRACe:AVERage?"
        elif k in {"MAX", "MAXIMUM"}:
            cmd = "FETCh:DPX:TRACe:MAXimum?"
        elif k in {"MIN", "MINIMUM"}:
            cmd = "FETCh:DPX:TRACe:MINimum?"
        elif k == "MATH":
            cmd = "FETCh:DPX:TRACe:MATH?"
        else:
            raise ValueError(f"Unsupported DPX trace kind: {kind}")

        data = self.visa_handle.query_binary_values(cmd, datatype='f', is_big_endian=False)
        return np.array(data, dtype=np.float32)

    def get_dpx_bitmap(self) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Return the DPX bitmap as a 2D array and (rows, cols) shape.

        - With Option 200 installed -> float32 values in [0..1], shape (201, 801)
        - Without Option 200       -> uint16 values in [0..65535], shape (201, 501)
        """
        # First try float32; if that fails, fall back to uint16
        opt200 = self._has_opt_200()
        if opt200:
            raw = self.visa_handle.query_binary_values('FETCh:DPX:TRACe:BITMap?', datatype='f', is_big_endian=False)
            arr = np.array(raw, dtype=np.float32)
            cols = 801
            rows = 201
        else:
            raw = self.visa_handle.query_binary_values('FETCh:DPX:TRACe:BITMap?', datatype='H', is_big_endian=False)
            arr = np.array(raw, dtype=np.uint16)
            cols = 501
            rows = 201
        if arr.size != rows * cols:
            # As a safety, try to infer shape if instrument returns a different width
            # Some FW variants may use 801 columns even without opt200 or vice versa.
            # Prefer 201 rows as per manual and divide total size by 201.
            rows = 201
            if arr.size % rows != 0:
                raise RuntimeError(f"Unexpected DPX bitmap size: {arr.size}")
            cols = arr.size // rows
        bitmap = arr.reshape((rows, cols))
        return bitmap, (rows, cols)

    def get_dpx_axes(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute DPX frequency and amplitude axes matching the bitmap.

        Returns (freq_axis_Hz [cols], amp_axis_dBm [rows])
        Uses DISP:DPX:Y:OFFSET (top of axis) and :PDIVision (dB/div). There are ~10
        vertical divisions covering 201 pixels -> 20 px/div.
        """
        # Horizontal from DPX center/span (independent of Spectrum settings)
        f0 = float(self.ask("SENSE:DPX:FREQUENCY:CENTER?"))
        sp = float(self.ask("SENSE:DPX:FREQUENCY:SPAN?"))
        _, (rows, cols) = self.get_dpx_bitmap()  # also ensures current width
        f_axis = np.linspace(f0 - sp / 2.0, f0 + sp / 2.0, int(cols), dtype=np.float64)

        # Vertical amplitude axis
        top_dbm = float(self.ask("DISP:DPX:Y:OFFS?")) if False else float(self.ask("DISP:DPX:Y:OFFSET?"))
        db_per_div = float(self.ask("DISP:DPX:Y:PDIV?")) if False else float(self.ask("DISP:DPX:Y:PDIVISION?"))
        # 10 divisions, 201 rows (top->bottom). Per-pixel step:
        step_db = db_per_div / 20.0
        amp_axis = top_dbm - step_db * np.arange(rows, dtype=np.float64)
        return f_axis, amp_axis

    # ------------------------------
    # Spectrogram line (non‑DPX SGRAM)
    # ------------------------------
    def get_spectrogram_line(self) -> np.ndarray:
        """Fetch a Spectrogram line via FETCH:SGRAM?.
        Returns 1D float32 array representing the current line.
        """
        data = self.visa_handle.query_binary_values('FETCH:SGRAM?', datatype='f', is_big_endian=False)
        return np.array(data, dtype=np.float32)

    # ------------------------------
    # Display / view control helpers
    # ------------------------------
    def select_dpx_view(self) -> None:
        """Ensure DPX view is opened and selected (idempotent)."""
        # Use appendix F mapping: NEW DPX then SELECT DPX. Ignore errors if already active.
        try:
            self.write("DISP:GEN:MEAS:NEW DPX")  # DISPLAY:GENERAL:MEASVIEW:NEW DPX
        except Exception:
            pass
        try:
            self.write("DISP:GEN:MEAS:SEL DPX")  # DISPLAY:GENERAL:MEASVIEW:SELECT DPX
        except Exception:
            pass


# ------------------------------
# Minimal usage example (not executed by QCoDeS Station)
# ------------------------------
if __name__ == "__main__":
    # Example: adapt IP as needed
    addr = "TCPIP0::192.168.0.50::inst0::INSTR"
    rsa = Tektronix_RSA6120A("rsa", address=addr)

    # Basic spectrum setup
    rsa.center(1.0e9)
    rsa.span(40e6)
    rsa.rbw_auto(True)
    rsa.points(2401)

    # Acquire spectrum trace
    rsa.single_sweep()
    y = rsa.get_spectrum_trace(1)
    f = rsa.get_freq_axis(len(y))
    print(f"Spectrum points: {len(y)}; f[0]={f[0]:.1f} Hz .. f[-1]={f[-1]:.1f} Hz")

    # DPX capture
    rsa.select_dpx_view()
    rsa.single_sweep()
    dpx_avg = rsa.get_dpx_trace('AVER')
    bitmap, shape = rsa.get_dpx_bitmap()
    f_axis, a_axis = rsa.get_dpx_axes()
    print(f"DPX avg len={len(dpx_avg)}; bitmap shape={shape}")
