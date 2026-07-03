"""
Link-budget calculator for through-wall UWB radar (test 0a predictor).

Answers: given legal UWB transmit power, how much signal-to-noise margin is
left after the echo travels to a person through a wall and back?

    margin > 0 dB  -> person should be detectable in that scenario
    margin < 0 dB  -> not detectable with these parameters

Every constant is a named parameter with a source note so the model can be
audited and updated when real 0a data arrives. All bookkeeping is in decibels:
gains add, losses subtract.

Usage:
    python link_budget.py                 # default: Novelda X7-like radar
    python link_budget.py --waterfall drywall 3.0
    python link_budget.py --rcs -13 --nf 10   # pessimistic what-if

No dependencies beyond the standard library.
"""

import argparse
import math
from dataclasses import dataclass, field

C = 299_792_458.0  # speed of light, m/s


def db(x: float) -> float:
    """Linear ratio -> decibels."""
    return 10.0 * math.log10(x)


# ---------------------------------------------------------------------------
# Radar parameters (defaults approximate the Novelda X7 dev kit)
# ---------------------------------------------------------------------------

@dataclass
class RadarParams:
    # --- RF front end -------------------------------------------------------
    center_freq_hz: float = 7.875e9
    # Novelda X7 center frequency. Sets wavelength -> aperture in the radar
    # equation. Higher f = smaller wavelength = less energy captured per rx
    # antenna, and (per briefing S4) worse wall penetration.

    bandwidth_hz: float = 0.5e9
    # Instantaneous bandwidth. X4 was ~1.4 GHz; CONFIRM for X7 with Novelda
    # (briefing S9 action item). Sets: (a) legal total power, (b) noise floor,
    # (c) range resolution c/2B (~10.7 cm at 1.4 GHz).

    tx_eirp_dbm_per_mhz: float = -41.3
    # FCC part 15 UWB average EIRP density limit (47 CFR 15.510 indoor
    # limit is the same -41.3 dBm/MHz in the 3.1-10.6 GHz band).
    # EIRP already includes tx antenna gain -- do NOT add it again.

    rx_antenna_gain_dbi: float = 5.0
    # Receive antenna gain. Small patch/Vivaldi on module: 3-6 dBi typical.

    noise_figure_db: float = 8.0
    # Receiver noise figure (how much noise the electronics add on top of
    # thermal physics). CMOS UWB receivers: ~6-10 dB.

    # --- Target -------------------------------------------------------------
    human_rcs_dbsm: float = -3.0
    # Human radar cross-section, dB relative to 1 m^2. Literature at low GHz:
    # roughly -10 dBsm (0.1 m^2, side/crouched) to 0 dBsm (1 m^2, frontal
    # adult). -3 dBsm (0.5 m^2) is the common mid value. This is the softest
    # number in the model -- vary it +/-7 dB for best/worst case.

    # --- Processing gain (what makes tiny UWB power workable) ---------------
    prf_hz: float = 40.0e6
    # Pulse repetition frequency. Novelda-class chips fire tens of millions
    # of pulses per second; X4 was 40.5 MHz. CONFIRM for X7.

    frame_rate_hz: float = 200.0
    # Radar frames output per second after on-chip averaging. All pulses
    # within a frame are summed coherently: N = prf/frame_rate pulses/frame
    # -> gain 10*log10(N). At 40 MHz / 200 fps -> 2e5 pulses -> +53 dB.

    coherent_time_s: float = 1.0
    # Slow-time integration: how long we can keep summing frames before the
    # target's own motion (breathing ~ cm-scale) breaks phase coherence.
    # ~0.5-2 s is realistic for a quasi-still person. Gain 10*log10(frames).
    # NOTE: this is exactly the coherence question test 0d probes.

    integration_efficiency_db: float = -3.0
    # Reality tax: integration is never perfectly coherent (clock jitter,
    # motion, windowing). Budget a few dB below ideal.

    # --- Detection ----------------------------------------------------------
    detection_threshold_db: float = 13.0
    # Post-processing SNR needed to call a detection reliably (classic
    # radar rule of thumb: ~13 dB -> Pd 90% at Pfa 1e-6 for a steady target).

    def wavelength_m(self) -> float:
        return C / self.center_freq_hz

    def range_resolution_m(self) -> float:
        return C / (2.0 * self.bandwidth_hz)


# ---------------------------------------------------------------------------
# Walls: one-way attenuation in dB (radar pays this TWICE)
# ---------------------------------------------------------------------------
# Sources: NIST IR 6055 (Stone, "EM signal attenuation in construction
# materials") and the 3-8 GHz survey values quoted in the briefing S4.
# Values are for the ~7-8 GHz end of the band, i.e. worst case for the X7;
# a 3 GHz radar would see the low end of each range or better.

WALLS: dict[str, dict] = {
    "no_wall":        {"one_way_db": 0.0,
                       "note": "free-space baseline / open doorway"},
    "drywall":        {"one_way_db": 2.0,
                       "note": "single 13 mm gypsum sheet: ~0.5-3 dB"},
    "interior_wall":  {"one_way_db": 4.0,
                       "note": "2x drywall + wood studs + insulation: ~3-6 dB"},
    "wood_door":      {"one_way_db": 3.5,
                       "note": "solid wood ~4 cm: ~2-5 dB"},
    "brick":          {"one_way_db": 22.0,
                       "note": "~10 cm clay brick: ~15-30 dB at 7-8 GHz"},
    "hollow_block":   {"one_way_db": 15.0,
                       "note": "20 cm hollow CMU + render (Gulf/Saudi typical): "
                               "~11 dB at 2 GHz measured; ~12-20 dB at 7-8 GHz"},
    "concrete_20cm":  {"one_way_db": 30.0,
                       "note": "20 cm poured concrete: 25-35 dB (NIST, 3-8 GHz)"},
    "rebar_concrete": {"one_way_db": 38.0,
                       "note": "reinforced concrete: add rebar scattering; 30+ dB"},
}


# ---------------------------------------------------------------------------
# The budget itself
# ---------------------------------------------------------------------------

@dataclass
class Budget:
    """Ordered waterfall of (label, dB value) plus summary numbers."""
    lines: list = field(default_factory=list)
    snr_db: float = 0.0
    margin_db: float = 0.0

    def add(self, label: str, value: float):
        self.lines.append((label, value))


def compute(p: RadarParams, wall_one_way_db: float, range_m: float) -> Budget:
    b = Budget()
    lam = p.wavelength_m()

    # 1. Legal transmit power: density limit scaled by occupied bandwidth.
    #    -41.3 dBm/MHz + 10log10(BW in MHz). 1400 MHz -> ~ -9.8 dBm total
    #    (about 0.1 milliwatt -- one ten-thousandth of a phone).
    tx_dbm = p.tx_eirp_dbm_per_mhz + db(p.bandwidth_hz / 1e6)
    b.add(f"Tx average EIRP (FCC {p.tx_eirp_dbm_per_mhz} dBm/MHz "
          f"x {p.bandwidth_hz/1e6:.0f} MHz)", tx_dbm)

    # 2. Radar equation, monostatic:
    #      Pr = EIRP * Gr * lambda^2 * sigma / ((4pi)^3 * R^4)
    #    Split into readable pieces. R^4 (not R^2!) because energy spreads
    #    out on the way there AND the way back -- range is brutal.
    spread_db = db(lam**2 / ((4 * math.pi) ** 3 * range_m**4))
    b.add(f"Two-way spreading + rx aperture at R={range_m:g} m "
          f"(lambda={lam*100:.1f} cm)", spread_db)
    b.add(f"Human RCS ({p.human_rcs_dbsm:+.0f} dBsm)", p.human_rcs_dbsm)
    b.add("Rx antenna gain", p.rx_antenna_gain_dbi)

    # 3. Wall, paid twice (out and back).
    b.add(f"Wall loss two-way (2 x {wall_one_way_db:g} dB)",
          -2.0 * wall_one_way_db)

    received_dbm = tx_dbm + spread_db + p.human_rcs_dbsm \
        + p.rx_antenna_gain_dbi - 2.0 * wall_one_way_db

    # 4. Noise floor: thermal physics (-174 dBm/Hz at room temp) times
    #    bandwidth, plus receiver noise figure.
    noise_dbm = -174.0 + db(p.bandwidth_hz) + p.noise_figure_db
    b.add(f"Noise floor (-174 + 10log10(B) + NF {p.noise_figure_db:g} dB)",
          -noise_dbm)  # shown as a gain-vs-noise step in the waterfall

    raw_snr = received_dbm - noise_dbm
    b.add("= single-frame-pulse raw SNR", raw_snr)

    # 5. Processing gain -- the whole reason this works at all.
    pulses_per_frame = p.prf_hz / p.frame_rate_hz
    g_fast = db(pulses_per_frame)
    b.add(f"Coherent pulse integration ({pulses_per_frame:.0f} pulses/frame)",
          g_fast)

    frames = p.coherent_time_s * p.frame_rate_hz
    g_slow = db(frames)
    b.add(f"Slow-time integration ({frames:.0f} frames over "
          f"{p.coherent_time_s:g} s)", g_slow)

    b.add("Integration efficiency loss", p.integration_efficiency_db)

    b.snr_db = raw_snr + g_fast + g_slow + p.integration_efficiency_db
    b.add("= post-processing SNR", b.snr_db)

    # 6. Detection margin.
    b.add(f"Detection threshold ({p.detection_threshold_db:g} dB)",
          -p.detection_threshold_db)
    b.margin_db = b.snr_db - p.detection_threshold_db
    b.add("= SNR MARGIN", b.margin_db)
    return b


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def print_waterfall(p: RadarParams, wall: str, range_m: float):
    w = WALLS[wall]
    b = compute(p, w["one_way_db"], range_m)
    print(f"\nWaterfall: {wall} ({w['note']}), range {range_m:g} m")
    print("-" * 72)
    for label, v in b.lines:
        marker = ">>" if label.startswith("=") else "  "
        print(f"{marker} {label:<62}{v:+8.1f} dB")
    print("-" * 72)
    verdict = "DETECTABLE" if b.margin_db > 0 else "NOT detectable"
    print(f"Verdict: {verdict} (margin {b.margin_db:+.1f} dB)\n")


def print_matrix(p: RadarParams, ranges=(2.0, 3.0, 4.0, 6.0)):
    print(f"\nSNR margin (dB) -- radar: {p.center_freq_hz/1e9:.3f} GHz, "
          f"BW {p.bandwidth_hz/1e9:.1f} GHz, RCS {p.human_rcs_dbsm:+.0f} dBsm, "
          f"integration {p.coherent_time_s:g} s")
    print(f"Range resolution: {p.range_resolution_m()*100:.1f} cm\n")
    header = f"{'wall':<16}" + "".join(f"{r:>8.0f} m" for r in ranges)
    print(header)
    print("-" * len(header))
    for name, w in WALLS.items():
        row = f"{name:<16}"
        for r in ranges:
            m = compute(p, w["one_way_db"], r).margin_db
            flag = " " if m > 6 else ("?" if m > 0 else "x")
            row += f"{m:>+7.1f}{flag} "
        print(row)
    print("\nLegend:  (blank) comfortable   ? marginal (0-6 dB)   x fails")
    print("Note: margins assume a QUASI-STILL person and ideal clutter")
    print("cancellation; treat anything under ~10 dB as at-risk in practice.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--waterfall", nargs=2, metavar=("WALL", "RANGE_M"),
                    help=f"print full budget for one scenario; walls: "
                         f"{', '.join(WALLS)}")
    ap.add_argument("--freq", type=float, help="center frequency, GHz")
    ap.add_argument("--bw", type=float, help="bandwidth, GHz")
    ap.add_argument("--rcs", type=float, help="human RCS, dBsm")
    ap.add_argument("--nf", type=float, help="noise figure, dB")
    ap.add_argument("--tint", type=float, help="coherent integration time, s")
    args = ap.parse_args()

    p = RadarParams()
    if args.freq: p.center_freq_hz = args.freq * 1e9
    if args.bw:   p.bandwidth_hz = args.bw * 1e9
    if args.rcs is not None: p.human_rcs_dbsm = args.rcs
    if args.nf:   p.noise_figure_db = args.nf
    if args.tint: p.coherent_time_s = args.tint

    if args.waterfall:
        wall, r = args.waterfall[0], float(args.waterfall[1])
        if wall not in WALLS:
            ap.error(f"unknown wall '{wall}'; choose from: {', '.join(WALLS)}")
        print_waterfall(p, wall, r)
    else:
        print_matrix(p)
        print_waterfall(p, "drywall", 3.0)
        print_waterfall(p, "concrete_20cm", 3.0)


if __name__ == "__main__":
    main()
