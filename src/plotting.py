"""Figure helper for the toy demo (toy illustration on synthetic data).

If matplotlib is installed it is used with the Agg backend. If it is missing
or fails, a tiny standard-library PNG renderer draws a simpler black and
white version, so results/figure.png is always written.
"""
import math
import struct
import zlib

# 5x7 bitmap font: 7 rows per glyph, 5 bits per row (leftmost pixel = 0x10).
_FONT = {
    "A": "0E1111111F1111", "B": "1E11111E11111E", "C": "0E11101010110E",
    "D": "1C12111111121C", "E": "1F10101E10101F", "F": "1F10101E101010",
    "G": "0E11101711110F", "H": "1111111F111111", "I": "0E04040404040E",
    "J": "0702020202120C", "K": "11121418141211", "L": "1010101010101F",
    "M": "111B1515111111", "N": "11111915131111", "O": "0E11111111110E",
    "P": "1E11111E101010", "Q": "0E11111115120D", "R": "1E11111E141211",
    "S": "0F10100E01011E", "T": "1F040404040404", "U": "1111111111110E",
    "V": "11111111110A04", "W": "1111111515150A", "X": "11110A040A1111",
    "Y": "1111110A040404", "Z": "1F01020408101F",
    "0": "0E11131519110E", "1": "040C040404040E", "2": "0E11010204081F",
    "3": "1F02040201110E", "4": "02060A121F0202", "5": "1F101E0101110E",
    "6": "0608101E11110E", "7": "1F010204080808", "8": "0E11110E11110E",
    "9": "0E11110F01020C",
    " ": "00000000000000", ".": "00000000000C0C", ",": "000000000C0408",
    "-": "0000001F000000", "(": "02040808080402", ")": "08040202020408",
    "/": "00010204081000", "%": "18190204081303", ":": "000C0C000C0C00",
    "=": "00001F001F0000", "+": "0004041F040400",
}


def save_figure(path, xlabels, series, bars, title):
    """Two panels: recall lines (left) and bytes per vector bars (right).

    Returns the name of the renderer that was used.
    """
    try:
        _matplotlib_figure(path, xlabels, series, bars, title)
        return "matplotlib"
    except Exception:
        _fallback_figure(path, xlabels, series, bars, title)
        return "built-in PNG writer, matplotlib not available"


def _matplotlib_figure(path, xlabels, series, bars, title):
    """Black and white friendly matplotlib version (888 x 528 px)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = list(range(len(xlabels)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 4.4), dpi=120)
    styles = [("-", "o", "black", "black"), ("--", "s", "dimgray", "white")]
    for (label, vals), (ls, mk, col, face) in zip(series, styles):
        ax1.plot(x, vals, linestyle=ls, marker=mk, color=col,
                 markerfacecolor=face, label=label)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel("bits per dimension (f32 = full precision)", fontsize=9)
    ax1.set_ylabel("recall")
    ax1.set_title("(a) neighbor and search recall", fontsize=10)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8, loc="lower right")
    ax2.bar(x, bars, color="lightgray", edgecolor="black", hatch="//")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_xlabel("bits per dimension (f32 = full precision)", fontsize=9)
    ax2.set_ylabel("stored bytes per vector")
    ax2.set_title("(b) memory per vector", fontsize=10)
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)


class _Canvas:
    """Minimal 8-bit grayscale raster with lines, boxes, text and PNG output."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.p = bytearray([255]) * (w * h)

    def dot(self, x, y, g):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.p[y * self.w + x] = g

    def rect(self, x0, y0, x1, y1, g):
        x0, x1 = max(0, int(x0)), min(self.w - 1, int(x1))
        y0, y1 = max(0, int(y0)), min(self.h - 1, int(y1))
        if x1 < x0:
            return
        for y in range(y0, y1 + 1):
            row = y * self.w
            self.p[row + x0:row + x1 + 1] = bytes([g]) * (x1 - x0 + 1)

    def line(self, x0, y0, x1, y1, g=0, dash=0, thick=2):
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err, step = dx + dy, 0
        while True:
            if not dash or (step // dash) % 2 == 0:
                for ox in range(thick):
                    for oy in range(thick):
                        self.dot(x0 + ox, y0 + oy, g)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            step += 1

    def box(self, x0, y0, x1, y1, g):
        for a, b, c, d in ((x0, y0, x1, y0), (x0, y1, x1, y1),
                           (x0, y0, x0, y1), (x1, y0, x1, y1)):
            self.line(a, b, c, d, g, thick=1)

    def text(self, x, y, s, scale=2, g=0):
        x, y = int(x), int(y)
        for ch in s.upper():
            h = _FONT.get(ch, _FONT[" "])
            for r in range(7):
                bits = int(h[2 * r:2 * r + 2], 16)
                for c in range(5):
                    if (bits >> (4 - c)) & 1:
                        self.rect(x + c * scale, y + r * scale,
                                  x + (c + 1) * scale - 1,
                                  y + (r + 1) * scale - 1, g)
            x += 6 * scale

    def save(self, path):
        w, h = self.w, self.h
        raw = b"".join(b"\x00" + bytes(self.p[y * w:(y + 1) * w])
                       for y in range(h))

        def chunk(tag, data):
            body = tag + data
            return (struct.pack(">I", len(data)) + body
                    + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


def _tw(s, scale=2):
    """Text width in pixels."""
    return len(s) * 6 * scale


def _fmt(t):
    return str(int(t)) if float(t).is_integer() else f"{t:g}"


def _marker(cv, x, y, filled):
    x, y = int(x), int(y)
    cv.rect(x - 4, y - 4, x + 4, y + 4, 0 if filled else 255)
    if not filled:
        cv.box(x - 4, y - 4, x + 4, y + 4, 0)


def _panel(cv, box, xlabels, series, bars, ymax, yticks, ylabel, title, xlabel):
    """Draw one axes box with optional line series and optional bars."""
    x0, y0, x1, y1 = box
    n = len(xlabels)
    xs = [x0 + 24 + i * (x1 - x0 - 48) / (n - 1) for i in range(n)]

    def yp(v):
        return y1 - (min(v, ymax) / ymax) * (y1 - y0)

    cv.text(x0, y0 - 50, title)
    cv.text(x0, y0 - 24, ylabel)
    for t in yticks:
        yy = yp(t)
        cv.line(x0, yy, x1, yy, 225, thick=1)
        lab = _fmt(t)
        cv.text(x0 - 8 - _tw(lab), yy - 7, lab)
    if bars is not None:
        for x, v in zip(xs, bars):
            cv.rect(x - 10, yp(v), x + 10, y1 - 1, 170)
            cv.box(x - 10, yp(v), x + 10, y1, 0)
    cv.line(x0, y0, x0, y1, 0)
    cv.line(x0, y1, x1, y1, 0)
    for x, lab in zip(xs, xlabels):
        cv.line(x, y1, x, y1 + 5, 0, thick=1)
        cv.text(x - _tw(lab) / 2, y1 + 10, lab)
    cv.text(x0 + (x1 - x0 - _tw(xlabel)) / 2, y1 + 34, xlabel)
    for k, (label, vals) in enumerate(series):
        g = 0 if k == 0 else 90
        pts = [(x, yp(v)) for x, v in zip(xs, vals)]
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            cv.line(xa, ya, xb, yb, g, dash=6 * k)
        for x, y in pts:
            _marker(cv, x, y, filled=(k == 0))
        ly = y1 + 58 + 20 * k
        cv.line(x0, ly + 7, x0 + 30, ly + 7, g, dash=6 * k)
        _marker(cv, x0 + 15, ly + 7, filled=(k == 0))
        cv.text(x0 + 40, ly, label)


def _fallback_figure(path, xlabels, series, bars, title):
    """Standard-library version of the same two panels (840 x 520 px)."""
    cv = _Canvas(840, 520)
    cv.text(20, 12, title)
    xl = "BITS PER DIM (F32 = FLOAT)"
    _panel(cv, (80, 80, 410, 420), xlabels, series, None, 1.0,
           [0, 0.25, 0.5, 0.75, 1.0], "RECALL",
           "(A) NEIGHBOR AND SEARCH RECALL", xl)
    top_val = max(bars)
    step = next((s for s in (10, 20, 25, 50, 100, 200, 500, 1000)
                 if top_val / s <= 5), 1000)
    top = step * math.ceil(top_val / step)
    ticks = [i * step for i in range(int(top // step) + 1)]
    _panel(cv, (510, 80, 820, 420), xlabels, [], bars, top, ticks,
           "BYTES", "(B) MEMORY PER VECTOR", xl)
    cv.save(path)
