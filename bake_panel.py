"""Draws the list of controls into panel.npz. Only needed to change its words:  pip install pillow numpy"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROWS = [("W A S D", "Fly"), ("Q  E", "Down, up"), ("Shift", "Fly faster"), ("Drag", "Turn"), ("Scroll", "Zoom"), ("B", "Front, back"), ("H", "Home"), None,
        ("C", "Wind it"), ("T", "Slow motion"), ("\u2190  \u2192", "Speed"), ("\u2191  \u2193", "Volume"), ("Space", "Take apart"), ("X", "See through"), ("M", "Mute"), ("R", "From the start"), None,
        ("F", "Full screen"), ("Tab", "Hide this"), ("Esc", "Quit")]
S, H, GAP, W, KEY = 3, 23, 11, 208, 74       # drawn three times its size
font = lambda name, size: ImageFont.truetype(f"{sys.argv[1] if len(sys.argv) > 1 else '/usr/share/fonts/opentype/inter'}/{name}.otf", size * S)
A, B = font("Inter-Medium", 11), font("Inter-Regular", 13)
tall = sum(H if r else GAP for r in ROWS); im = Image.new("L", (W * S, tall * S)); d = ImageDraw.Draw(im); y, tops = 0, []
for r in ROWS:
    if not r: y += GAP; continue
    tops.append(y / tall); w = d.textlength(r[0], font=A) / S
    d.rounded_rectangle([(KEY - w - 14) * S, (y + 2) * S, KEY * S, (y + H - 3) * S], 4 * S, outline=95, width=S)
    d.text(((KEY - 7 - w) * S, (y + H / 2 - .5) * S), r[0], 215, font=A, anchor="lm"); d.text(((KEY + 13) * S, (y + H / 2 - .5) * S), r[1], 185, font=B, anchor="lm"); y += H
np.savez_compressed(Path(__file__).parent / "panel.npz", image=np.array(im), size=[W, tall], tops=tops, row=H / tall, keys=[r[0] for r in ROWS if r])
print(im.size)
