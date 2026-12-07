"""fibra 0.2.6: tuner buttons act on mouse-down, so a click whose pointer
moves off the button before the release still acts (matplotlib's Button acts
only when press and release both land inside it)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.backend_bases import MouseEvent       # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fibra.gui.base import PressButton               # noqa: E402


def _centre(ax):
    bb = ax.get_window_extent()
    return (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2


def test_press_button_acts_on_mouse_down():
    fig = plt.figure(figsize=(4, 3))
    c = fig.canvas
    other = fig.add_axes([0.1, 0.1, 0.3, 0.2])
    b = PressButton(fig.add_axes([0.6, 0.6, 0.3, 0.2]), "Add")
    hits = []
    b.on_clicked(lambda e: hits.append(e.button))
    c.draw()
    x, y = _centre(b.ax)
    ox, oy = _centre(other)
    # press on the button, release far outside it: acts once
    MouseEvent("button_press_event", c, x, y, 1)._process()
    MouseEvent("button_release_event", c, ox, oy, 1)._process()
    assert len(hits) == 1
    # any mouse button
    MouseEvent("button_press_event", c, x, y, 3)._process()
    MouseEvent("button_release_event", c, x, y, 3)._process()
    assert len(hits) == 2
    # a press elsewhere, released on the button: does not act
    MouseEvent("button_press_event", c, ox, oy, 1)._process()
    MouseEvent("button_release_event", c, x, y, 1)._process()
    assert len(hits) == 2
    # a grab left by a lost release does not block the next click
    c.grab_mouse(other)
    MouseEvent("button_press_event", c, x, y, 1)._process()
    assert len(hits) == 3
    plt.close(fig)


def test_every_tuner_uses_the_press_button():
    import glob
    import re
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for p in glob.glob(os.path.join(here, "fibra", "gui", "*.py")):
        for ln in open(p):
            m = re.match(r"\s*from matplotlib\.widgets import (.*)$", ln)
            if m and "_MplButton" not in ln:
                assert not re.search(r"\bButton\b", m.group(1)), (p, ln)


def test_right_click_in_both_macos_numberings():
    """matplotlib's Tk backend swaps buttons 2 and 3 on macOS; with Tk 8.6.11
    or later the right button is already 3, so the swap delivers it as 2.
    Both count as a right click, and so does control-click."""
    from fibra.gui.base import mouse_kind
    fig = plt.figure()
    c = fig.canvas
    ev = lambda b, mods=None: MouseEvent("button_press_event", c, 10, 10, b,
                                         **({"modifiers": frozenset(mods)} if mods else {}))
    assert mouse_kind(ev(1)) == "primary"
    assert mouse_kind(ev(3)) == "secondary"
    assert mouse_kind(ev(2)) == "secondary"
    assert mouse_kind(ev(1, {"ctrl"})) == "secondary"
    assert mouse_kind(ev(8)) is None
    plt.close(fig)


def test_identify_undo(tmp_path):
    """Undo restores the marked lines before the last Add / Delete, refits
    when a fit existed, and 'u' while typing in a box does not undo."""
    import numpy as np
    from astropy.io import fits
    from matplotlib.backend_bases import KeyEvent
    from fibra.containers import RSS
    from fibra.gui import wavecal_gui as W
    x = np.arange(2000.0)
    row = 10.0 + sum(500.0 * np.exp(-0.5 * ((x - c) / 2.0) ** 2) for c in (300, 800, 1400))
    RSS(flux=np.tile(row, (5, 1)), var=np.ones((5, 2000)), header=fits.Header()).write(
        str(tmp_path / "arc.fits"))
    (tmp_path / "ll.txt").write_text("6000\n6100\n6200\n")
    plt.show = lambda *a, **k: None
    g = W.IdentifyGUI(arc_path=str(tmp_path / "arc.fits"), linelist=str(tmp_path / "ll.txt"),
                      ref_ap=2)
    g._load(None)
    c = g.fig.canvas
    c.draw()

    def press(ax):
        x0, y0 = _centre(ax)
        MouseEvent("button_press_event", c, x0, y0, 1)._process()
        MouseEvent("button_release_event", c, x0, y0, 1)._process()

    for px, w in ((300.0, "6000"), (800.0, "6100"), (1400.0, "6200")):
        g.sel = px
        g.t_wave.set_val(w)
        press(g.b_add.ax)
    press(g.b_fit.ax)
    assert len(g.marks) == 3 and g.sol is not None
    g.sel = 803.0
    press(g.b_del.ax)
    assert sorted(g.marks) == [300.0, 1400.0]
    press(g.b_undo.ax)                                   # the Delete is undone
    assert sorted(g.marks) == [300.0, 800.0, 1400.0] and g.sol is not None
    KeyEvent("key_press_event", c, "u")._process()      # the last Add is undone
    assert sorted(g.marks) == [300.0, 800.0]
    KeyEvent("key_press_event", c, "ctrl+z")._process()
    assert sorted(g.marks) == [300.0]
    g.t_wave.begin_typing()
    KeyEvent("key_press_event", c, "u")._process()      # typing: not an undo
    g.t_wave.stop_typing()
    assert sorted(g.marks) == [300.0]
    plt.close(g.fig)


if __name__ == "__main__":
    import pathlib, tempfile
    with tempfile.TemporaryDirectory() as d:
        test_identify_undo(pathlib.Path(d))
    test_right_click_in_both_macos_numberings()
    test_press_button_acts_on_mouse_down()
    test_every_tuner_uses_the_press_button()
    print("ok")
