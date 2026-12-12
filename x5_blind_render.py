"""Preserve original joint centres and time samples for X5's blinded human review."""
import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

W, H, AA = 896, 640, 2
YAW, ELEVATION = 34, 16
A, B = math.radians(YAW), math.radians(ELEVATION)
CA, SA, CB, SB = math.cos(A), math.sin(A), math.cos(B), math.sin(B)
# Right, screen-down, depth toward watcher. Dataset is Y-up.
BASIS = np.array(((CA, 0., -SA), (SA*SB, -CB, CA*SB), (SA*CB, SB, CA*CB))).T
# HumanML3D joint order, matching mld/data/humanml/utils/paramUtil.py
CHAINS = ((0, 2, 5, 8, 11), (0, 1, 4, 7, 10), (0, 3, 6, 9, 12, 15),
          (9, 14, 17, 19, 21), (9, 13, 16, 18, 20))
PALETTE = ((225, 100, 54), (0, 144, 161), (49, 73, 107))  # R, L, centre
EDGE_LIST = [(x, y, color) for chain, color in zip(CHAINS, [0, 1, 2, 0, 1])
             for x, y in zip(chain, chain[1:])]
SIDES = {y: c for x, y, c in EDGE_LIST} | {0: 2}
FEET = (7, 8, 10, 11)


def framing(motions):
    """Fit all methods, all frames together. Never refit or track per method or frame."""
    raw = np.vstack([j.reshape(-1, 3) for j in motions])
    ground = raw.copy()
    ground[:, 1] = 0
    uv = np.vstack([raw, ground]) @ BASIS[:, :2]
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    pixels = min(280., (W-116) / (hi[0]-lo[0]), (H-116) / (hi[1]-lo[1]))
    return dict(scale_px_m=float(pixels), center_uv_m=((hi+lo)*0.5).tolist())


def tint(c, factor):
    return tuple(min(255, round(k*factor)) for k in c)


@lru_cache(maxsize=160)
def sphere(radius, palette):
    d = 2 * radius + 1
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1] / radius
    r2 = x*x + y*y
    z = np.sqrt((1-r2).clip(0))
    light = np.clip(-0.40*x - 0.65*y + 0.65*z, 0, 1)
    spec = np.clip(-0.21*x - 0.34*y + 0.916*z, 0, 1)**16
    rgb = (0.64 + 0.44*light[:, :, None]) * np.array(PALETTE[palette]) + spec[:, :, None]*34
    rgb[r2 > 0.83] *= 0.65
    output = np.zeros((d, d, 4), 'uint8')
    output[:, :, :3] = rgb.clip(0, 255)
    output[:, :, 3] = np.where(r2 <= 1, 255, 0)
    return Image.fromarray(output)


@lru_cache(maxsize=64)
def shadow(radius):
    vertical = max(2, round(radius * SB))
    y, x = np.ogrid[-vertical:vertical+1, -radius:radius+1]
    alpha = np.exp(-3.7*((x/radius)**2 + (y/vertical)**2))
    img = np.empty((2*vertical+1, 2*radius+1, 4), 'uint8')
    img[:, :, :3] = [39, 61, 86]
    img[:, :, 3] = 45 * alpha
    return Image.fromarray(img)


class Camera:
    def __init__(self, frame):
        self.s = frame["scale_px_m"] * AA
        self.off = np.array([W/2, H/2, 0]) * AA - np.array([*frame["center_uv_m"], 0]) * self.s
        high = self.background()
        self.high = high
        self.low = high.resize((W, H), Image.Resampling.BOX)

    def background(self):
        w, h = W*AA, H*AA
        high = Image.new("RGB", (w, h))
        draw = ImageDraw.Draw(high, 'RGBA')
        for yp in range(h):
            t = min(1., yp / (h * .92))
            draw.line((0, yp, w, yp), fill=(round(247-17*t), round(250-13*t), round(253-11*t)))
        # Draw a world-anchored 25 cm lattice. Two metres behind the back of
        # the action this gradually fades into a plain studio background.
        for axis in [0, 2]:
            for k in range(-120, 121):
                seg = np.zeros((2, 3))
                seg[:, axis] = k * 0.25
                seg[:, 2-axis] = [-36., 36.]
                points = np.rint(seg @ BASIS * self.s + self.off).astype(int)
                color = (92, 120, 149, 76 if k % 4 == 0 else 42)
                draw.line((tuple(points[0,:2]),tuple(points[1,:2])), fill=color, width=AA if k%4==0 else 1)
        # Keep fine lines near the feet. Fade towards the top of the frame.
        for yp in range(int(h*.64)):
            opacity = int(233 * max(0., 1-yp/(h*.64))**1.2)
            draw.line((0, yp, w, yp), fill=(247,250,253,opacity))
        return high

    def frame(self, world):
        p = world @ BASIS * self.s + self.off
        floor = world[list(FEET)].copy()
        floor[:, 1] = 0
        feet = floor @ BASIS * self.s + self.off
        xy = np.vstack([p[:, :2], feet[:, :2]])
        border = math.ceil(0.22*self.s/AA) + 4
        x0, y0 = np.maximum(0, np.floor(xy.min(axis=0)/AA).astype(int)-border)
        x1, y1 = np.minimum((W,H), np.ceil(xy.max(axis=0)/AA).astype(int)+border)
        crop = self.high.crop((x0*AA, y0*AA, x1*AA, y1*AA))
        p[:, :2] -= [x0*AA, y0*AA]
        feet[:, :2] -= [x0*AA, y0*AA]
        # Soft ground projection gives a fixed visual reference without
        # imposing a contact threshold or snapping a foot to the ground.
        sh = shadow(max(12, int(self.s*0.20)))
        for x,y,_ in feet:
            crop.paste(sh,(int(round(x))-sh.width//2,int(round(y))-sh.height//2),sh)
        draw = ImageDraw.Draw(crop)
        parts = []
        for i,j,c in EDGE_LIST:
            diameter = .076 if c == 2 else (.057 if j in (4,5,7,8) else .046)
            width = max(3*AA, round(diameter*self.s))
            # Depth-sort short segments to resolve limbs that cross in projection.
            a, b = p[i], p[j]
            prev = a
            splits = 3 if np.linalg.norm(a-b) > .26*self.s else 1
            for t in range(1, splits+1):
                q = b if t == splits else a + (b-a)*(t/splits)
                parts.append(((q[2]+prev[2])/2, False, c, width, prev, q))
                prev = q
        for i,q in enumerate(p):
            r = {15: .108, 0: .055, 9: .052, 12: .041, 20: .039, 21: .039}.get(i, .034)
            parts.append((q[2] + r*self.s*0.82, True, SIDES[i], max(2*AA, round(self.s*r)), q, q))

        for _, joint, color, size, a, b in sorted(parts, key=lambda item:item[0]):
            x,y = int(round(a[0])),int(round(a[1]))
            if joint:
                img = sphere(size, color)
                crop.paste(img,(x-size, y-size),img)
            else:
                dx, dy = int(round(b[0])), int(round(b[1]))
                col = PALETTE[color]
                line = (x,y,dx,dy)
                draw.line(line,fill=tint(col,.55),width=size+2)
                draw.line(line,fill=col,width=size)
                # Thin continuous reflection along each rounded segment.
                shift = max(1, size//7)
                draw.line((x-shift,y-shift,dx-shift,dy-shift),fill=tint(col,1.17),width=max(1,size//4))
        img = self.low.copy()
        img.paste(crop.resize((x1-x0, y1-y0), Image.Resampling.BOX), (x0, y0))
        return img

