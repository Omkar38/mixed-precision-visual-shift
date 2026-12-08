#!/usr/bin/env python3
"""Regenerate the report figures from the analysis reports in results/.

Writes pipeline.pdf (method overview) and delta.pdf (Delta by cap and
severity). Output directory is given on the command line; it defaults to
the untracked report figures directory.

Usage:  python scripts/make_figures.py [OUTPUT_DIR] [RESULTS_DIR]
"""
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'submission/Final/figures')
RES = Path(sys.argv[2] if len(sys.argv) > 2 else 'results')
OUT.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.gridspec import GridSpec

# ====================  Figure 1: method overview  ====================
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.gridspec import GridSpec

FP16 = "#1F3C88"      # solid navy  = full precision
NF4  = "#A9C2EA"      # light blue  = 4-bit
INK  = "#1A1A1A"
GREY = "#8A8A8A"
PANEL= "#1F3C88"

fig = plt.figure(figsize=(6.5, 2.00))
gs  = GridSpec(1, 3, width_ratios=[1.00, 1.22, 1.05], wspace=0.30,
               left=0.012, right=0.988, top=0.885, bottom=0.025)

def panel_title(ax, txt):
    ax.set_title(txt, loc='left', fontsize=7.4, fontweight='bold',
                 color=PANEL, pad=4.0)

def rbox(ax,x,y,w,h,label,fc="#FFFFFF",ec=GREY,fs=6.2,bold=False,tc=INK):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.0",
                 fc=fc,ec=ec,lw=0.8,zorder=3))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=fs,
            color=tc,zorder=4,weight='bold' if bold else 'normal',linespacing=1.3)

def arr(ax,x1,y1,x2,y2,c=GREY,lw=0.85,ls='-'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=7,
                 lw=lw,color=c,ls=ls,shrinkA=1,shrinkB=1,zorder=2))

# ---------------------------------------------------------------- panel (a)
ax = fig.add_subplot(gs[0]); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis('off')
panel_title(ax, "(a)  split, then corrupt")

rbox(ax, 26, 83, 48, 13, "CelebA images", fc="#F3F6FC", ec=PANEL, bold=True, tc=PANEL)
arr(ax, 50, 83, 50, 70)
ax.text(52.5, 76.0, "split by image\nand identity", fontsize=6.0, color=INK,
        ha='left', va='center', linespacing=1.25)

rbox(ax,  2, 56, 44, 13, "DEVELOPMENT", fc="#FFFFFF", ec=PANEL, fs=6.4, bold=True, tc=PANEL)
rbox(ax, 54, 56, 44, 13, "TEST",        fc="#FFFFFF", ec=PANEL, fs=6.4, bold=True, tc=PANEL)
arr(ax, 50, 70, 24, 69.5); arr(ax, 50, 70, 76, 69.5)

# condition chips under each split
chips = ["clean", "D1", "D2", "B1", "B2"]
for x0 in (2, 54):
    arr(ax, x0+22, 56, x0+22, 42)
    for i, c in enumerate(chips):
        w = 14.4 if i == 0 else 6.6
        xs = x0 + [-0.6, 14.6, 22.0, 29.4, 36.8][i]
        ax.add_patch(Rectangle((xs, 29), w, 11, fc="#FFFFFF", ec=GREY, lw=0.6, zorder=3))
        ax.text(xs+w/2, 36.5, c, ha='center', va='center', fontsize=6.2, color=INK, zorder=4)

ax.text(50, 21.0, "5 conditions generated AFTER the split",
        ha='center', va='center', fontsize=6.2, color=INK, style='italic')
ax.add_patch(Rectangle((1, 25.0), 97, 21, fc="none", ec=PANEL, lw=0.7, ls=(0,(2.2,1.6)), zorder=1))


# ---------------------------------------------------------------- panel (b)
ax = fig.add_subplot(gs[1]); ax.axis('off')
panel_title(ax, "(b)  candidates under a cap")

bx = ax.inset_axes([0.17, 0.11, 0.80, 0.70])
cands = [  # (vision, connector, language)  bits ; measured weight bytes
    (0,0,0, 1_556_898_080), (0,1,0, 1_587_421_408),
    (1,0,0, 2_147_801_504), (1,1,0, 2_178_324_832),
    (0,0,1, 3_872_143_136), (0,1,1, 3_902_666_464),
    (1,0,1, 4_463_046_560), (1,1,1, 4_493_569_888),
]
CAP = 3_902_666_464  # the 3.90 GB cap
for i,(v,c,l,b) in enumerate(cands):
    y = i
    bx.barh(y, b/1e9, height=0.62, color=FP16 if l else NF4,
            edgecolor='white', lw=0.5, zorder=3)
    for j,bit in enumerate((v,c,l)):      # precision swatches
        bx.add_patch(Rectangle((-0.62+j*0.18, y-0.26), 0.15, 0.52,
                     fc=FP16 if bit else NF4, ec='white', lw=0.4,
                     clip_on=False, zorder=4))
bx.axvline(CAP/1e9, color="#C0392B", lw=1.0, ls=(0,(2.4,1.4)), zorder=5)
bx.text(CAP/1e9-0.08, 7.9, "cap", fontsize=6.2, color="#C0392B",
        ha='right', va='center', weight='bold')
bx.axhspan(3.5, 7.6, xmin=0.0, xmax=1.0, color='none')
bx.set_xlim(0, 5.0); bx.set_ylim(-0.75, 8.1)
bx.set_yticks([]); bx.set_xticks([0,1,2,3,4,5])
bx.set_xticklabels(["0","1","2","3","4","5"], fontsize=6.0)
bx.set_xlabel("measured weight memory (GB)", fontsize=6.4, labelpad=1.5)
bx.tick_params(axis='x', length=2, pad=1)
for s in ('top','right','left'): bx.spines[s].set_visible(False)
bx.spines['bottom'].set_linewidth(0.6)
bx.text(-0.62, 8.45, "V C L", fontsize=6.4, color=INK, ha='left', va='center')

ax.text(0.02, 0.985, " ", transform=ax.transAxes)
leg = ax.inset_axes([0.17, 0.875, 0.80, 0.075]); leg.axis('off')
leg.add_patch(Rectangle((0.00,0.1),0.055,0.8, fc=FP16, ec='none'))
leg.text(0.075, 0.5, "FP16", fontsize=6.2, va='center', color=INK)
leg.add_patch(Rectangle((0.21,0.1),0.055,0.8, fc=NF4, ec='none'))
leg.text(0.285, 0.5, "NF4", fontsize=6.2, va='center', color=INK)
leg.text(0.45, 0.5, "331 modules audited", fontsize=6.0,
         va='center', color=GREY)
leg.set_xlim(0,1); leg.set_ylim(0,1)

# ---------------------------------------------------------------- panel (c)
ax = fig.add_subplot(gs[2]); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis('off')
panel_title(ax, "(c)  select twice, score once")

rbox(ax,  2, 80, 43, 13, "clean\ndev rows",     fc="#FFFFFF", ec=GREY, fs=6.1)
rbox(ax, 55, 80, 43, 13, "degraded\ndev rows",  fc="#FFFFFF", ec=PANEL, fs=6.1, tc=PANEL)
arr(ax, 23.5, 80, 23.5, 66); arr(ax, 76.5, 80, 76.5, 66)
ax.text(50, 73, "argmax", fontsize=6.4, color=GREY, ha='center', va='center', style='italic')

rbox(ax,  2, 52, 43, 13, "config A", fc="#F3F6FC", ec=GREY,  fs=6.4, bold=True)
rbox(ax, 55, 52, 43, 13, "config B", fc="#F3F6FC", ec=PANEL, fs=6.4, bold=True, tc=PANEL)
arr(ax, 23.5, 52, 40, 38); arr(ax, 76.5, 52, 60, 38)

rbox(ax,  8, 24, 84, 13, "the SAME degraded test rows", fc="#FFFFFF", ec=PANEL,
     fs=6.0, bold=True, tc=PANEL)
arr(ax, 50, 24, 50, 16)
ax.text(50, 9.0, r"$\Delta$ = acc(B) $-$ acc(A)", fontsize=7.6, color=PANEL,
        ha='center', va='center', weight='bold')


fig.savefig(OUT / "pipeline.pdf", metadata={"CreationDate": None})
print("wrote", OUT / "pipeline.pdf")


# ====================  Figure 2: Delta by cap  ====================
import json

NAVY="#1F3C88"; BAND="#E8EEF9"; GREY="#8A8A8A"

files=[("dark-1","darkness 0.6"),("dark-2","darkness 0.35"),
       ("blur-1","blur $\\sigma$=0.5"),("blur-2","blur $\\sigma$=1.0")]

fig,axes=plt.subplots(1,4,figsize=(6.5,1.78),sharey=True)
fig.subplots_adjust(left=0.085,right=0.995,top=0.80,bottom=0.30,wspace=0.16)

for ax,(sev,label) in zip(axes,files):
    a=json.load(open(RES/f"analysis-{sev}.json"))
    caps=[c["cap_bytes"]/1e9 for c in a["caps"]]
    pts=[c["primary"]["delta_percentage_points"] for c in a["caps"]]
    lo=[p-(c.get("primary_interval") or {}).get("ci_low",p) for p,c in zip(pts,a["caps"])]
    hi=[(c.get("primary_interval") or {}).get("ci_high",p)-p for p,c in zip(pts,a["caps"])]
    x=list(range(len(caps)))

    # the decisive band: caps where exactly one FP16-backbone candidate fits
    ax.axvspan(2.5,4.5,color=BAND,zorder=0)
    ax.axhline(0,color=GREY,lw=0.7,zorder=1)
    ax.errorbar(x,pts,yerr=[lo,hi],fmt='o',color=NAVY,ms=3.4,lw=1.1,
                capsize=2.0,capthick=1.0,zorder=3)

    ax.set_title(label,fontsize=7.0,color=NAVY,pad=3.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:.2f}" for c in caps],rotation=90,fontsize=5.5)
    ax.tick_params(axis='x',length=1.8,pad=1.2)
    ax.tick_params(axis='y',length=2.0,labelsize=6.2)
    ax.set_xlim(-0.6,len(caps)-0.4); ax.set_ylim(-1.45,1.45)
    ax.set_yticks([-1,0,1])
    for s in ('top','right'): ax.spines[s].set_visible(False)
    for s in ('left','bottom'): ax.spines[s].set_linewidth(0.6)

axes[0].set_ylabel(r"$\Delta$ (pp)",fontsize=7.0,labelpad=1.5)
axes[0].text(3.5,1.18,"decisive\ncap band",fontsize=5.3,color=NAVY,
             ha='center',va='center',linespacing=1.15,zorder=4)
fig.text(0.54,0.035,"measured weight-memory cap (GB)",ha='center',fontsize=6.8)
fig.savefig(OUT / "delta.pdf", metadata={"CreationDate": None})
print("wrote", OUT / "delta.pdf")
