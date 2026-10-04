"""
test_data_quality -- the ticker-reuse filter, pinned in both directions.

WHY BOTH DIRECTIONS. The first version of this filter used an absolute price
floor and rejected NVDA, because auto_adjust back-adjusts splits and NVIDIA's
legitimate 2011 close in this panel is $0.36. A filter is only as good as the
false positives it does NOT produce, so every test here has a matching
must-retain case.

The must-reject names are all symbols that were retired and later reassigned:
FB (Facebook -> META, symbol reused), EMC (acquired by Dell 2016), S (Sprint ->
SentinelOne), BEAM (Beam Inc spirits -> Beam Therapeutics), SE (Spectra Energy
-> Sea Limited). yfinance returns the NEW company's prices under the OLD symbol,
with no error and no gap.

TWO LAYERS, because the vendor is not a fixed input.

  OFFLINE  Synthetic series shaped like each documented failure, run through
           the real filter against the real vendored membership file. No
           network, deterministic, runs in CI. This is what proves the filter
           LOGIC is right.
  LIVE     (marked `network`) The same pins against whatever yfinance serves
           today. Downloads the panel on first run (~4 min), then reads cache/.

WHY THE LIVE TEST CHANGED (2026-10). It asked "is every must-reject symbol that
appears in panel.columns also in panel_rejects()". On a fresh pull it failed on
MHS and COL. Not because a reused symbol got through: yfinance now returns NO
DATA for either one, and yf.download still emits a column for a failed ticker,
all NaN. panel_rejects() skips empty series by design (missing data announces
itself; it is not the wrong company), so the test was demanding something the
filter never promised, from a column that held nothing. The question that
actually matters is whether the name can reach the tradable universe, so the
live test now asks that of every must-reject symbol, keeps the original
assertion for every one that still prices, and names the ones that went empty
instead of counting them as caught.

Run:  pytest test_data_quality.py               (everything)
      pytest -m "not network" test_data_quality.py   (offline layer only)
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import formation as F

MUST_REJECT = ["FB", "EMC", "S", "BEAM", "SE", "STI", "SHLD", "SPLS",
               "MHS", "SBNY", "MI", "COL", "CPWR"]
MUST_RETAIN = ["NVDA", "AAPL", "KO", "NVR", "AIV", "FSLR", "SEDG", "MSFT", "JNJ"]


# ------------------------------------------------------------------ shared audit
def _priced(panel, t):
    return t in panel.columns and bool(panel[t].notna().any())


def reuse_audit(panel, rejects, names=MUST_REJECT):
    """What the filter did with each must-reject symbol. Used by BOTH layers.

    missed    priced, and panel_rejects() let it through
    leaked    eligible in at least one window: {ticker: [window indices]}
    unpriced  the vendor returned nothing, so there was nothing to reject
    """
    present = [t for t in names if t in panel.columns]
    missed = [t for t in present if _priced(panel, t) and t not in rejects]
    unpriced = [t for t in present if not _priced(panel, t)]
    leaked = {}
    for w in F.windows():
        for t in set(F.members(w, panel)) & set(present):
            leaked.setdefault(t, []).append(w.index)
    return missed, leaked, unpriced


# ------------------------------------------------------------------ offline layer
IDX = pd.bdate_range("2011-01-03", "2026-06-29")


def _geo(start_px, end_px, start=None, end=None):
    """A smooth geometric path from start_px to end_px on [start, end], NaN outside."""
    s = pd.Series(np.nan, index=IDX)
    live = (IDX >= pd.Timestamp(start or IDX[0])) & (IDX <= pd.Timestamp(end or IDX[-1]))
    s[live] = np.exp(np.linspace(np.log(start_px), np.log(end_px), int(live.sum())))
    return s


def _synthetic_panel(unpriced=()):
    """One column per documented failure mode, plus the cases that must survive.

    Shapes come from the measurements in formation.panel_rejects' docstring and
    from the fresh 2026-10 pull. Membership comes from the real vendored file.
    """
    cols = {
        # reused symbol: a later listing priced long after the index spell ended
        "MHS": _geo(25.0, 40.0, start="2020-01-02"),         # member 2003-08..2012-04
        "SBNY": _geo(2.15, 0.45, start="2024-08-15"),        # member 2021-12..2023-03
        # overlaps membership, but the terminal (unadjusted) price is a stub
        "COL": _geo(5.0, 0.05),
        "CPWR": _geo(2.31, 0.008),
        # foreign listing spliced onto Paramount: ~80,000 then $3
        "PARA": pd.concat([_geo(82_962.0, 79_000.0, start="2021-02-12",
                                end="2025-06-30").dropna(),
                           _geo(3.20, 3.01, start="2025-07-01").dropna()]
                          ).reindex(IDX),
        # must survive
        "NVDA": _geo(0.36, 194.97),        # split back-adjustment, sub-$1 early
        "NVR": _geo(1_500.0, 7_000.0),     # genuinely in the thousands
        "BRK-B": _geo(75.0, 480.0),        # dotted upstream, dashed in yfinance
        "AAPL": _geo(10.0, 270.0),
        "KO": _geo(25.0, 70.0),
    }
    panel = pd.DataFrame(cols, index=IDX)
    for t in unpriced:
        panel[t] = np.nan                  # what yf.download emits for a failed ticker
    return panel


@pytest.fixture(scope="module")
def synth_then():
    """The vendor as it was when the study ran: MHS and COL priced, wrongly."""
    F._PANEL_BAD.clear()
    return _synthetic_panel()


@pytest.fixture(scope="module")
def synth_now():
    """The vendor as of the 2026-10 pull: MHS and COL come back all-NaN."""
    F._PANEL_BAD.clear()
    return _synthetic_panel(unpriced=("MHS", "COL"))


@pytest.mark.parametrize("ticker, why", [
    ("MHS", "never overlap membership"),
    ("SBNY", "never overlap membership"),
    ("COL", "terminal price"),
    ("CPWR", "terminal price"),
])
def test_offline_reused_symbol_is_rejected(synth_then, ticker, why):
    rej = F.panel_rejects(synth_then)
    assert ticker in rej, f"{ticker} got past panel_rejects"
    assert why in rej[ticker], f"{ticker} rejected for the wrong reason: {rej[ticker]}"


@pytest.mark.parametrize("ticker", ["NVDA", "NVR", "BRK-B", "AAPL", "KO"])
def test_offline_legitimate_name_is_retained(synth_then, ticker):
    rej = F.panel_rejects(synth_then)
    assert ticker not in rej, f"filter rejected a legitimate company: {rej.get(ticker)}"


def test_offline_class_shares_are_checked_not_skipped():
    """The 56b50fa regression: BRK.B and BF.B matched no spell, so the membership
    check was skipped for them. An unmatched symbol must not mean 'no check'."""
    for t in ("BRK-B", "BF-B"):
        assert F._membership_spells(t), f"{t} matched no membership spell"


def test_offline_para_is_caught_at_formation(synth_then):
    """PARA passes the panel-level checks (it ends at a plausible $3) and is
    caught by the formation median instead. Pin that W23 still drops it."""
    rej = {}
    names = F.members(F.windows()[23], synth_then, rejects=rej)
    assert "PARA" not in names
    assert "above" in rej.get("PARA", ""), f"PARA dropped for the wrong reason: {rej}"


def test_offline_filter_reaches_members(synth_then):
    """Guard the guard: a rejected name must also be absent from members(), and a
    clean one present, or every test above passes while bad names still trade."""
    names = F.members(F.windows()[0], synth_then)
    assert "CPWR" not in names and "COL" not in names
    assert {"AAPL", "KO", "NVDA"} <= set(names)


def test_offline_audit_has_teeth(synth_then):
    """If the filter rejected nothing, the audit the live test relies on must say so."""
    missed, _, _ = reuse_audit(synth_then, rejects={})
    assert set(missed) == {"MHS", "SBNY", "COL", "CPWR"}


def test_offline_unpriced_symbol_is_missing_not_missed(synth_now):
    """The exact 2026-10 vendor state. MHS and COL are all-NaN columns: they are
    not rejected (nothing to reject) and they cannot become eligible anywhere."""
    rej = F.panel_rejects(synth_now)
    missed, leaked, unpriced = reuse_audit(synth_now, rej)
    assert set(unpriced) == {"MHS", "COL"}
    assert "MHS" not in rej and "COL" not in rej
    assert not missed, f"priced must-reject names got through: {missed}"
    assert not leaked, f"must-reject names reached the universe: {leaked}"


# ------------------------------------------------------------------ live layer
@pytest.fixture(scope="module")
def panel():
    p = F.download()
    F.coverage(p)            # a rate-limited pull is all-NaN columns; fail loudly
    return p


@pytest.fixture(scope="module")
def rejects(panel):
    return F.panel_rejects(panel)


@pytest.mark.network
def test_reused_symbols_are_rejected(panel, rejects):
    missed, leaked, unpriced = reuse_audit(panel, rejects)
    assert not missed, (
        f"these symbols were reassigned to a different company and the filter let "
        f"them through: {missed}")
    assert not leaked, f"reused symbols are eligible to trade: {leaked}"
    if unpriced:
        warnings.warn(f"yfinance returned no prices for {unpriced}; nothing to reject, "
                      f"and none of them is eligible in any window", stacklevel=1)
    assert len(unpriced) < len([t for t in MUST_REJECT if t in panel.columns]), (
        "the vendor returns nothing for every must-reject symbol, so this live check "
        "is vacuous -- re-derive the list rather than deleting the test")


@pytest.mark.network
def test_legitimate_names_are_retained(panel, rejects):
    """The NVDA guard. A price floor on back-adjusted data deletes real companies."""
    killed = {t: rejects[t] for t in MUST_RETAIN if t in rejects}
    assert not killed, f"filter rejected legitimate companies: {killed}"


@pytest.mark.network
def test_nvda_is_the_specific_regression(panel):
    """Pin the exact case that broke: NVDA's back-adjusted early price is sub-$1."""
    if "NVDA" not in panel.columns:
        pytest.skip("NVDA not in panel")
    s = panel["NVDA"].dropna()
    assert s.iloc[0] < 1.0, (
        "NVDA's early back-adjusted price is no longer sub-$1, so this regression "
        "no longer reproduces -- re-derive the guard rather than deleting it")
    assert s.iloc[-1] > 100.0
    assert "NVDA" not in F.panel_rejects(panel)


@pytest.mark.network
def test_max_px_sits_above_the_real_outlier(panel):
    """NVR really trades in the thousands. The ceiling must clear it."""
    if "NVR" not in panel.columns:
        pytest.skip("NVR not in panel")
    assert float(panel["NVR"].dropna().max()) < F.MAX_PX


@pytest.mark.network
def test_filter_actually_removes_pairs_from_the_universe(panel):
    """Guard the guard: if members() ignored the filter, every test above passes
    while the contaminated names still trade."""
    w = F.windows()[23]                      # the window PARA contaminated
    rej = {}
    names = F.members(w, panel, rejects=rej)
    assert "PARA" not in names, "PARA is still eligible in W23 -- filter not wired in"


if __name__ == "__main__":
    p = F.download()
    r = F.panel_rejects(p)
    print(f"panel-level rejections: {len(r)}\n")
    missed, leaked, unpriced = reuse_audit(p, r)
    killed = {t: r[t] for t in MUST_RETAIN if t in r}
    print(f"must-reject let through : {missed or 'none'}")
    print(f"must-reject eligible    : {leaked or 'none'}")
    print(f"must-reject unpriced    : {unpriced or 'none'}")
    print(f"must-retain wrongly cut : {killed or 'none'}")
    w = F.windows()[23]
    print(f"PARA eligible in W23    : {'PARA' in F.members(w, p)}")
    assert not missed and not leaked and not killed
    print("\nall data-quality tests passed")
