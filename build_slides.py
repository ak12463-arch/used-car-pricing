"""
Builds slides.pdf (title + 2 slides) from results/summary.json.
Run analysis.py first, then:
    python build_slides.py --name "Your Name" --repo "https://github.com/you/used-car-pricing"
"""
import argparse
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

HERE = Path(__file__).parent
RES = HERE / "results"

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="[Your Name]")
ap.add_argument("--repo", default="https://github.com/[your-username]/used-car-pricing")
args = ap.parse_args()

S = json.loads((RES / "summary.json").read_text())
fit, auc = S["test_fit"], S["auction"]
coef = S["reduced_model"]["coef"] if S["reduced_model"] else S["full_model"]["coef"]
full = S["full_model"]

W, H = 960, 540
INK, MUTED, RULE = HexColor("#191919"), HexColor("#666666"), HexColor("#dddddd")
BLUE, ORANGE, PANEL = HexColor("#257de0"), HexColor("#f47230"), HexColor("#f5f6f8")
GOOD, BAD = HexColor("#0b7a2a"), HexColor("#c0392b")
M = 48  # margin


def money(v, sign=False):
    s = f"${abs(v):,.0f}"
    if v < 0:
        return "-" + s
    return ("+" + s) if sign else s


def para(c, text, x, y_top, w, size=11, color=INK, lead=None, bold=False):
    st = ParagraphStyle("p", fontName="Helvetica-Bold" if bold else "Helvetica",
                        fontSize=size, leading=lead or size * 1.35, textColor=color)
    p = Paragraph(text, st)
    _, h = p.wrap(w, 1000)
    p.drawOn(c, x, y_top - h)
    return y_top - h


def header(c, kicker, title, page):
    c.setFillColor(BLUE); c.rect(0, H - 6, W, 6, stroke=0, fill=1)
    c.setFillColor(MUTED); c.setFont("Helvetica", 10)
    c.drawString(M, H - 36, kicker.upper())
    y = para(c, title, M, H - 44, W - 2 * M, size=21, bold=True, lead=26)
    c.setFillColor(MUTED); c.setFont("Helvetica", 8)
    c.drawRightString(W - M, 18, f"{page}")
    return y


def section(c, label, x, y, w):
    c.setFillColor(BLUE); c.setFont("Helvetica-Bold", 9.5)
    c.drawString(x, y, label.upper())
    c.setStrokeColor(RULE); c.setLineWidth(0.8); c.line(x, y - 5, x + w, y - 5)
    return y - 12


c = canvas.Canvas(str(HERE / "slides.pdf"), pagesize=(W, H))
c.setTitle("Used car prices: should the dealer buy this car?")

# ------------------------------------------------------------------ title
c.setFillColor(BLUE); c.rect(0, 0, 14, H, stroke=0, fill=1)
c.setFillColor(MUTED); c.setFont("Helvetica", 13)
c.drawString(80, 340, "PRICING MODEL FOR AUCTION BUYING")
para(c, "Used car prices: should the dealer buy this car?", 80, 325, 760,
     size=36, bold=True, lead=42)
c.setFillColor(INK); c.setFont("Helvetica", 18)
c.drawString(80, 180, args.name)
c.setFillColor(BLUE); c.setFont("Helvetica", 14)
c.drawString(80, 152, args.repo)
c.linkURL(args.repo, (80, 146, 80 + c.stringWidth(args.repo, "Helvetica", 14), 166))
c.setFillColor(MUTED); c.setFont("Helvetica", 11)
c.drawString(80, 128, "Code and analysis: every number on these slides is reproduced by analysis.py")
c.showPage()

# ------------------------------------------------------------------ slide 1
mi, ag = coef["Mileage_K"]["coef"], coef["Age_Years"]["coef"]
hp, acc = coef["Horsepower"]["coef"], coef["Accident"]["coef"]
p_own = full["coef"]["Num_Owners"]["p_value"]
top = header(c, "1 / The model",
             f"The model prices a car to within about {money(fit['v1']['rmse'])}; "
             f"guessing the average misses by {money(fit['baseline']['rmse'])}", 2)

lx, lw = M, 390
y = top - 22
y = section(c, "Data", lx, y, lw)
y = para(c, f"<b>Source:</b> the dealer's own lot sales, last 12 months. "
            f"<b>{S['n_total']} cars</b>, one row each.<br/>"
            f"<b>Split:</b> random 70/30 (seed {S['seed']}). "
            f"<b>{S['n_train']} training cars</b> fit the model; "
            f"<b>{S['n_test']} test cars</b> are held back to check it.", lx, y, lw, 10.5)
y -= 16
y = section(c, "Model", lx, y, lw)
y = para(c, "<b>Linear regression</b> of sale price ($) on mileage, age, horsepower "
            "and accident history.", lx, y, lw, 10.5)
y -= 6
rows = [
    ("Every 10,000 more miles", money(mi * 10)),
    ("Every year older", money(ag)),
    ("Every 10 more horsepower", money(hp * 10, sign=True)),
    ("Accident on the history report", money(acc)),
]
for lab, val in rows:
    c.setFillColor(INK); c.setFont("Helvetica", 10.5); c.drawString(lx + 8, y - 11, lab)
    c.setFillColor(GOOD if val.startswith("+") else BAD); c.setFont("Helvetica-Bold", 10.5)
    c.drawRightString(lx + lw - 8, y - 11, val)
    y -= 17
y -= 2
y = para(c, f"All four are clear price drivers (p &lt; 0.001). "
            f"<b>Dropped: number of previous owners</b> (p = {p_own:.2f}); once mileage "
            f"and age are known, it adds nothing. Adjusted R<super>2</super> on the training "
            f"cars: {full['adj_r2']:.3f} with it, <b>{S['v1_adj_r2']:.3f} without it (v1)</b>, "
            f"so the simpler model is handed over.", lx, y, lw, 9.5, color=MUTED)
y -= 16
y = section(c, "Fit on the 72 test cars", lx, y, lw)
# fit table
cols = [lx + 8, lx + 200, lx + 300]
c.setFont("Helvetica-Bold", 9.5); c.setFillColor(MUTED)
c.drawString(cols[0], y - 10, "")
c.drawRightString(cols[1] + 54, y - 10, "R")
c.setFont("Helvetica-Bold", 6.5); c.drawString(cols[1] + 54.5, y - 6, "2")
c.setFont("Helvetica-Bold", 9.5)
c.drawRightString(cols[2] + 80, y - 10, "Typical error")
y -= 26
for lab, k, col in [("Baseline: training average", "baseline", ORANGE), ("Model v1", "v1", BLUE)]:
    c.setFillColor(col); c.circle(cols[0] + 3, y + 4, 4, stroke=0, fill=1)
    c.setFillColor(INK); c.setFont("Helvetica", 10.5); c.drawString(cols[0] + 14, y, lab)
    c.setFont("Helvetica-Bold", 10.5)
    c.drawRightString(cols[1] + 60, y, f"{fit[k]['r2']:.2f}")
    c.drawRightString(cols[2] + 80, y, money(fit[k]["rmse"]))
    y -= 18

# chart
img_w = 470
img_h = img_w * 4.6 / 6.0
c.drawImage(str(RES / "pred_vs_actual.png"), W - M - img_w, 70, img_w, img_h)
para(c, "Each dot is a test car. The baseline guesses "
        f"{money(S['baseline_price'])} for every car (flat orange line); "
        "v1's guesses track the dashed line where prediction equals reality.",
     W - M - img_w + 40, 66, img_w - 40, 8.5, color=MUTED)
c.showPage()

# ------------------------------------------------------------------ slide 2
b, v = auc["baseline"], auc["v1"]
swing = v["total_profit"] - b["total_profit"]
top = header(c, "2 / The buying decision",
             f"Bidding with the model turns a {money(-b['total_profit'])} loss into a "
             f"{money(v['total_profit'])} profit on the same 40 cars: a {money(swing)} swing, "
             f"with fewer money-losing buys", 3)

y = top - 20
y = para(c, "<b>Rule:</b> buy a car only if <i>auction price + $1,500 prep cost</i> is below "
            "its predicted lot price; otherwise pass. The baseline predicts the same "
            f"{money(S['baseline_price'])} for every car, so it simply buys whatever is cheap. "
            "Tested on 40 lots from one recent auction (not used to fit the model); "
            "profit = later sale price - auction price - $1,500.",
         M, y, W - 2 * M, 11)

# comparison cards
y -= 22
cw, ch, gap = 270, 190, 24
x0 = M
metrics = [("Cars bought", "bought", lambda d: f"{d}"),
           ("Bought cars that lost money", "money_losers", lambda d: f"{d}"),
           ("Total profit", "total_profit", lambda d: money(d, sign=True)),
           ("Profit per car bought", "profit_per_car", lambda d: money(d, sign=True))]
for i, (name, k, col, d) in enumerate([("Baseline (average price)", "baseline", ORANGE, b),
                                         ("Model v1", "v1", BLUE, v)]):
    x = x0 + i * (cw + gap)
    c.setFillColor(PANEL); c.roundRect(x, y - ch, cw, ch, 6, stroke=0, fill=1)
    c.setFillColor(col); c.rect(x, y - 5, cw, 5, stroke=0, fill=1)
    c.setFillColor(INK); c.setFont("Helvetica-Bold", 13); c.drawString(x + 16, y - 28, name)
    yy = y - 62
    for lab, key, f in metrics:
        val = d[key]
        c.setFillColor(MUTED); c.setFont("Helvetica", 10.5); c.drawString(x + 16, yy, lab)
        if key in ("total_profit", "profit_per_car"):
            c.setFillColor(GOOD if val >= 0 else BAD)
        else:
            c.setFillColor(INK)
        c.setFont("Helvetica-Bold", 17 if key == "total_profit" else 14)
        c.drawRightString(x + cw - 16, yy, f(val))
        yy -= 32

# right column: what it means
rx = x0 + 2 * (cw + gap) + 10
rw = W - M - rx
yy = section(c, "What changes for the dealer", rx, y - 4, rw)
yy = para(c, f"<b>Losers cut from {b['money_losers']} of {b['bought']} buys to "
             f"{v['money_losers']} of {v['bought']}.</b> The baseline grabs cheap cars "
             "that are cheap for a reason (older, high-mileage); every car only it bought lost money.", rx, yy, rw, 10)
yy -= 8
yy = para(c, "<b>It also buys good cars the baseline skips</b>: newer, powerful cars "
             "priced above the average but below what they sell for; 8 of the 9 made money.",
          rx, yy, rw, 10)
yy -= 8
yy = para(c, f"<b>For context:</b> buying all 40 lots would have lost "
             f"{money(-auc['buy_all_40']['total_profit'])}.", rx, yy, rw, 10)

# caveat strip
para(c, f"<b>Caveats.</b> One auction of 40 cars is a small test. The model's typical error "
        f"({money(fit['v1']['rmse'])}) is larger than many cars' margins, which is why "
        f"{v['money_losers']} buys still lost money; requiring a safety margin above the "
        "$1,500 prep cost would trade a few buys for fewer losers. Worth re-checking on "
        "the next few auctions before relying on it fully.",
     M, y - ch - 28, W - 2 * M, 10.5, color=MUTED)
c.showPage()
c.save()
print("Wrote slides.pdf")
