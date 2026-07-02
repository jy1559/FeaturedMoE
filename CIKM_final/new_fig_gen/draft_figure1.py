"""
Figure 1 draft v5 — strict grid, zero overlaps
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42})

W, H = 14.0, 8.2
fig = plt.figure(figsize=(W, H), facecolor='white')
ax  = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

# ── Palette ──────────────────────────────────────────────────────
BLUE=  '#2980B9'; LBLUE=  '#D6EAF8'
ORANGE='#E67E22'; LORANGE='#FDEBD0'
GREEN= '#27AE60'
PURPLE='#8E44AD'
RED=   '#C0392B'
TEAL=  '#148F77'
GRAY=  '#7F8C8D'; LGRAY='#BDC3C7'
DARK=  '#2C3E50'
CAT = [BLUE, ORANGE, GREEN, RED, PURPLE]

# ── Helpers ──────────────────────────────────────────────────────
def box(ax, x, y, w, h, fc, ec, lw=1.4, alpha=1.0, pad=0.07, z=2):
    ax.add_patch(FancyBboxPatch((x,y), w, h,
        boxstyle=f'round,pad={pad}', facecolor=fc, edgecolor=ec,
        linewidth=lw, alpha=alpha, zorder=z))

def t(ax, x, y, s, fs=9, fw='normal', fc='black',
      ha='center', va='center', sty='normal', z=6):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, fontweight=fw,
            color=fc, style=sty, zorder=z, multialignment='center')

def arr(ax, x1, y1, x2, y2, fc='#444', lw=1.6, rad=0.0, z=4):
    ax.annotate('', xy=(x2,y2), xytext=(x1,y1),
        arrowprops=dict(arrowstyle='->', color=fc, lw=lw,
                        connectionstyle=f'arc3,rad={rad}'), zorder=z)

def items_row(ax, cx, cy, cols, r=0.155, sp=0.47):
    n=len(cols); x0=cx-(n-1)*sp/2
    for i,c in enumerate(cols):
        ax.add_patch(plt.Circle((x0+i*sp,cy), r, color=c, zorder=7))
        ax.add_patch(plt.Circle((x0+i*sp,cy), r, color='white', fill=False, lw=0.9, zorder=8))

def rep_arc(ax, x0, x1, y, c=RED, lw=0.85):
    ax.annotate('', xy=(x1,y+0.24), xytext=(x0,y+0.24),
        arrowprops=dict(arrowstyle='->', color=c, lw=lw,
                        connectionstyle='arc3,rad=-0.40'), zorder=5)

def pill(ax, x, y, w, h, fc, text, fs=7.5):
    box(ax, x, y, w, h, fc, fc, lw=0.8, pad=0.04, z=10)
    t(ax, x+w/2, y+h/2, text, fs=fs, fw='bold', fc='white', z=11)

def expert_slots(ax, x, y, w, h, color, n=3):
    """Draw n expert slots inside an expert group box."""
    slot_w = (w - 0.28) / n - 0.06
    for i in range(n):
        alpha = 1.0 - i*0.28
        xi = x + 0.14 + i*(slot_w+0.06)
        box(ax, xi, y+0.12, slot_w, h-0.24, color, color,
            lw=0.8, alpha=alpha, pad=0.04, z=5)
        t(ax, xi+slot_w/2, y+h/2, f'E{i+1}', fs=8, fw='bold', fc='white', z=6)

# ══════════════════════════════════════════════════════════════════
#  LAYOUT CONSTANTS (strict grid, no overlaps)
# ══════════════════════════════════════════════════════════════════
DIV  = 4.15          # divider between top (problem) and bottom (solution)
MARG = 0.20          # outer margin

# ── Column X positions ──────────────────────────────────────────
SB_X  = 0.35         # session box left edge
SB_W  = 2.85         # session box width
CUE_X = 3.50         # cue box left edge (bottom section)
CUE_W = 3.20         # cue box width
FB_X  = 4.85         # fixed block left (top section)
FB_W  = 2.50         # fixed block width
RTR_X = 7.88         # router circle center x
EX_X  = 9.05         # expert group left edge
EX_W  = 3.90         # expert group width

# ── Top section row Y centers (content starts at DIV+0.45) ──────
SH_A    = 1.52                    # session box height A
SH_B    = 1.38                    # session box height B

SB_Y_T  = 4.22                   # Session B: just above divider
SA_Y_T  = 5.90                   # Session A: above B with 0.30 gap

SA_CY_T = SA_Y_T + SH_A / 2
SB_CY_T = SB_Y_T + SH_B / 2

# ── Bottom section row Y centers ────────────────────────────────
SA_Y_B   = 2.10      # Session A bottom section y
SB_Y_B   = 0.28      # Session B bottom section y
ROW_A_CY = SA_Y_B + SH_A/2
ROW_B_CY = SB_Y_B + SH_B/2

RTR_Y = (ROW_A_CY + ROW_B_CY) / 2   # router center y

# ── Expert group Y in bottom section ────────────────────────────
EX_H = 1.00
EX_YA = ROW_A_CY - EX_H/2    # Tempo group y
EX_YB = ROW_B_CY - EX_H/2    # Memory group y

# ══════════════════════════════════════════════════════════════════
#  SECTION BACKGROUNDS
# ══════════════════════════════════════════════════════════════════
box(ax, MARG, DIV,  W-2*MARG, H-DIV-MARG,  '#F7F8FA', LGRAY,     lw=1.5, alpha=0.78)
box(ax, MARG, MARG, W-2*MARG, DIV-2*MARG,  '#F2FBF5', '#A9DFBF', lw=1.5, alpha=0.78)

# Section titles
t(ax, 0.55, H-MARG-0.28, '(a)', fs=11, fw='bold', fc=DARK, ha='left')
t(ax, 1.05, H-MARG-0.28,
  'Without behavioral routing — same computation for all sessions',
  fs=9.5, fc=GRAY, sty='italic', ha='left')

t(ax, 0.55, DIV-0.25, '(b)', fs=11, fw='bold', fc=DARK, ha='left')
t(ax, 1.05, DIV-0.25,
  'RouteRec — behavior-guided expert allocation',
  fs=9.5, fw='bold', fc=TEAL, ha='left')

# ══════════════════════════════════════════════════════════════════
#  (a) TOP SECTION — problem
# ══════════════════════════════════════════════════════════════════

# Session A
box(ax, SB_X, SA_Y_T, SB_W, SH_A, LBLUE, BLUE, lw=1.8)
t(ax, SB_X+SB_W/2, SA_Y_T+SH_A-0.28, 'Session A', fs=9.5, fw='bold', fc=BLUE)
t(ax, SB_X+SB_W/2, SA_Y_T+SH_A-0.58, 'rapid transitions', fs=8, fc=GRAY, sty='italic')
items_row(ax, SB_X+SB_W/2, SA_Y_T+0.90, CAT, sp=0.50)
ax.annotate('', xy=(SB_X+SB_W-0.12, SA_Y_T+0.38),
            xytext=(SB_X+0.12, SA_Y_T+0.38),
            arrowprops=dict(arrowstyle='->', color=LGRAY, lw=0.9))
t(ax, SB_X+SB_W/2, SA_Y_T+0.18, '⚡ short inter-item gaps', fs=7.5, fc=GRAY)

# Session B
box(ax, SB_X, SB_Y_T, SB_W, SH_B, LORANGE, ORANGE, lw=1.8)
t(ax, SB_X+SB_W/2, SB_Y_T+SH_B-0.28, 'Session B', fs=9.5, fw='bold', fc=ORANGE)
t(ax, SB_X+SB_W/2, SB_Y_T+SH_B-0.58, 'heavy repeater', fs=8, fc=GRAY, sty='italic')
items_row(ax, SB_X+SB_W/2, SB_Y_T+0.73,
          [CAT[0],CAT[0],CAT[2],CAT[0],CAT[0]], sp=0.50)
x0r = SB_X + SB_W/2 - 2*0.50
for dx in [1,2,3]:
    rep_arc(ax, x0r, x0r+dx*0.50, SB_Y_T+0.58)

# Fixed block
FB_Y = (SA_Y_T + SB_Y_T + SH_B) / 2 - 0.85
FB_H = 1.70
box(ax, FB_X, FB_Y, FB_W, FB_H, '#8E9FA8', '#6E7F80', lw=2.2)
t(ax, FB_X+FB_W/2, FB_Y+FB_H/2, 'Shared\nFixed Block', fs=11, fw='bold', fc='white')

# Arrows: sessions → fixed block
arr(ax, SB_X+SB_W, SA_CY_T, FB_X, FB_Y+FB_H*0.70, fc=DARK, lw=1.9)
arr(ax, SB_X+SB_W, SB_CY_T, FB_X, FB_Y+FB_H*0.30, fc=DARK, lw=1.9)

# Outputs
OUT_X = 8.25
arr(ax, FB_X+FB_W, FB_Y+FB_H*0.72, OUT_X, FB_Y+FB_H*0.85, fc=DARK, lw=1.9)
arr(ax, FB_X+FB_W, FB_Y+FB_H*0.28, OUT_X, FB_Y+FB_H*0.15, fc=DARK, lw=1.9)

box(ax, OUT_X, FB_Y+FB_H*0.70, 2.70, 0.58, '#D5D8DC', '#95A5A6', lw=1.3)
t(ax, OUT_X+1.35, FB_Y+FB_H*0.70+0.29, 'same expert path', fs=9, fc='#7F8C8D')
box(ax, OUT_X, FB_Y+FB_H*0.00, 2.70, 0.58, '#D5D8DC', '#95A5A6', lw=1.3)
t(ax, OUT_X+1.35, FB_Y+FB_H*0.00+0.29, 'same expert path', fs=9, fc='#7F8C8D')

t(ax, 11.28, FB_Y+FB_H*0.45, '✗', fs=26, fw='bold', fc=RED)
t(ax, 11.55, FB_Y+FB_H*0.20, 'behavioral\ndifferences\nignored',
  fs=8.5, fc=RED, ha='left', sty='italic')

# ══════════════════════════════════════════════════════════════════
#  (b) BOTTOM SECTION — RouteRec
# ══════════════════════════════════════════════════════════════════

# Session A (bottom)
box(ax, SB_X, SA_Y_B, SB_W, SH_A, LBLUE, BLUE, lw=1.8)
t(ax, SB_X+SB_W/2, SA_Y_B+SH_A-0.28, 'Session A', fs=9.5, fw='bold', fc=BLUE)
t(ax, SB_X+SB_W/2, SA_Y_B+SH_A-0.58, 'rapid transitions', fs=8, fc=GRAY, sty='italic')
items_row(ax, SB_X+SB_W/2, SA_Y_B+0.90, CAT, sp=0.50)
ax.annotate('', xy=(SB_X+SB_W-0.12, SA_Y_B+0.38),
            xytext=(SB_X+0.12, SA_Y_B+0.38),
            arrowprops=dict(arrowstyle='->', color=LGRAY, lw=0.9))
t(ax, SB_X+SB_W/2, SA_Y_B+0.18, '⚡ short inter-item gaps', fs=7.5, fc=GRAY)

# Session B (bottom)
box(ax, SB_X, SB_Y_B, SB_W, SH_B, LORANGE, ORANGE, lw=1.8)
t(ax, SB_X+SB_W/2, SB_Y_B+SH_B-0.28, 'Session B', fs=9.5, fw='bold', fc=ORANGE)
t(ax, SB_X+SB_W/2, SB_Y_B+SH_B-0.58, 'heavy repeater', fs=8, fc=GRAY, sty='italic')
items_row(ax, SB_X+SB_W/2, SB_Y_B+0.73,
          [CAT[0],CAT[0],CAT[2],CAT[0],CAT[0]], sp=0.50)
x0r = SB_X + SB_W/2 - 2*0.50
for dx in [1,2,3]:
    rep_arc(ax, x0r, x0r+dx*0.50, SB_Y_B+0.58)

# Cue extraction — Session A
CUE_YA = SA_Y_B + 0.22
CUE_HA = SH_A - 0.30
box(ax, CUE_X, CUE_YA, CUE_W, CUE_HA, LBLUE, BLUE, lw=1.8, z=3)
t(ax, CUE_X+CUE_W/2, CUE_YA+CUE_HA-0.28, 'Behavioral Cues', fs=9, fw='bold', fc=BLUE, z=6)
t(ax, CUE_X+CUE_W/2, CUE_YA+CUE_HA*0.55,
  'Tempo ↑↑   Focus ↑\nMemory  –    Popularity  –',
  fs=8.0, fc=DARK, z=6)
t(ax, CUE_X+CUE_W/2, CUE_YA+0.18,
  '→ Tempo-dominant', fs=7.5, fc=BLUE, sty='italic', z=6)

# Cue extraction — Session B
CUE_YB = SB_Y_B + 0.20
CUE_HB = SH_B - 0.28
box(ax, CUE_X, CUE_YB, CUE_W, CUE_HB, LORANGE, ORANGE, lw=1.8, z=3)
t(ax, CUE_X+CUE_W/2, CUE_YB+CUE_HB-0.28, 'Behavioral Cues', fs=9, fw='bold', fc=ORANGE, z=6)
t(ax, CUE_X+CUE_W/2, CUE_YB+CUE_HB*0.55,
  'Tempo  –    Focus  –\nMemory ↑↑  Popularity  –',
  fs=8.0, fc=DARK, z=6)
t(ax, CUE_X+CUE_W/2, CUE_YB+0.16,
  '→ Memory-dominant', fs=7.5, fc=ORANGE, sty='italic', z=6)

# Arrows: sessions → cue boxes
arr(ax, SB_X+SB_W, ROW_A_CY, CUE_X, CUE_YA+CUE_HA*0.60, fc=DARK, lw=1.9)
arr(ax, SB_X+SB_W, ROW_B_CY, CUE_X, CUE_YB+CUE_HB*0.60, fc=DARK, lw=1.9)

# Arrows: cue boxes → Router
arr(ax, CUE_X+CUE_W, CUE_YA+CUE_HA*0.60, RTR_X-0.68, RTR_Y+0.32, fc=DARK, lw=1.9, rad=-0.06)
arr(ax, CUE_X+CUE_W, CUE_YB+CUE_HB*0.60, RTR_X-0.68, RTR_Y-0.32, fc=DARK, lw=1.9, rad= 0.06)

# Router
ax.add_patch(plt.Circle((RTR_X, RTR_Y), 0.62, color='#ECF0F1', zorder=3))
ax.add_patch(plt.Circle((RTR_X, RTR_Y), 0.62, color=TEAL, fill=False, lw=2.2, zorder=4))
t(ax, RTR_X, RTR_Y, 'Router', fs=10, fw='bold', fc=TEAL, z=6)

# Arrows: Router → expert groups
arr(ax, RTR_X+0.62, RTR_Y+0.38, EX_X, EX_YA+EX_H/2, fc=BLUE,   lw=2.2)
arr(ax, RTR_X+0.62, RTR_Y-0.38, EX_X, EX_YB+EX_H/2, fc=ORANGE, lw=2.2)

# Tempo expert group
box(ax, EX_X, EX_YA, EX_W, EX_H, LBLUE, BLUE, lw=1.9, z=3)
t(ax, EX_X+EX_W/2, EX_YA+EX_H-0.24, 'Tempo Expert Group', fs=9.5, fw='bold', fc=BLUE, z=6)
expert_slots(ax, EX_X, EX_YA, EX_W, EX_H, BLUE)

# Memory expert group
box(ax, EX_X, EX_YB, EX_W, EX_H, LORANGE, ORANGE, lw=1.9, z=3)
t(ax, EX_X+EX_W/2, EX_YB+EX_H-0.24, 'Memory Expert Group', fs=9.5, fw='bold', fc=ORANGE, z=6)
expert_slots(ax, EX_X, EX_YB, EX_W, EX_H, ORANGE)

# Cue family legend — right of (b) title, compact
LFAM = [('Tempo', BLUE), ('Focus', GREEN), ('Memory', ORANGE), ('Popularity', PURPLE)]
LX0 = 6.20; LY = DIV - 0.32; LPW = 1.45; LPH = 0.28
for i, (name, c) in enumerate(LFAM):
    pill(ax, LX0 + i*(LPW+0.08), LY, LPW, LPH, c, name, fs=7.5)

# Check mark
t(ax, 13.30, RTR_Y, '✓', fs=28, fw='bold', fc=GREEN)
t(ax, 13.48, RTR_Y-0.40, 'behavior-\naware\npaths', fs=8.5, fc=GREEN, ha='left', sty='italic')

# ══════════════════════════════════════════════════════════════════
plt.savefig('/workspace/FeaturedMoE/CIKM_final/new_figures/figure1_draft.pdf',
            format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('/workspace/FeaturedMoE/CIKM_final/new_figures/figure1_draft.png',
            format='png', bbox_inches='tight', dpi=200)
print("Saved")
