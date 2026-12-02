"""
Ineichen-Perez 晴空模型反算熱圖：DNI 與 GHI 各兩張（pvlib 0.16.1 的公式）

    fh1 = exp(-h/8000), fh2 = exp(-h/1250)
    cg1 = 5.09e-5*h + 0.868, cg2 = 3.92e-5*h + 0.0387
    b   = 0.664 + 0.163/fh1

    DNI / I0 = b * exp[-0.09 * m * (TL - 1)]                              (Eq. 8)
    GHI / I0 = cg1 * cos(θz) * exp[-cg2 * m * (fh1 + fh2 * (TL - 1))]     (Eq. 11)

    m = airmass_absolute = airmass_relative(θz, Kasten-Young 1989) * p(h)/101325
    p(h) = pvlib.atmosphere.alt2pres(h)；perez_enhancement = False（pvlib 預設）

每種輻照各兩張：
    m = 3 固定 → 顏色 = 反算的 TL，等高線 TL = 2,3,4,5,6
    TL = 3 固定 → 顏色 = 反算的 m

GHI 式中有 cos(θz)：給定 m 與 h 時，θz 就是讓 Kasten-Young 氣團量乘上
p(h)/p0 等於 m 的那個視天頂角（與 pvlib get_clearsky 的計算鏈一致）。
DNI 式中沒有 cos(θz)，m 可以直接反算。
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from matplotlib import font_manager
from pvlib import atmosphere, clearsky

# 中文字型：Windows 用微軟正黑體，其他系統依序找替代字型
_fonts = {f.name for f in font_manager.fontManager.ttflist}
for _name in ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC",
              "WenQuanYi Zen Hei"]:
    if _name in _fonts:
        plt.rcParams["font.family"] = _name
        break
plt.rcParams["axes.unicode_minus"] = False

P0 = 101325.0
H = np.linspace(0, 4000, 401)            # 海拔 (m)

M_FIXED = 3.0                             # 反算 TL 時固定的 airmass_absolute
TL_FIXED = 3.0                            # 反算 m 時固定的 Linke turbidity

TL_LEVELS = [2, 3, 4, 5, 6]
TL_RANGE = (1.0, 10.0)
M_RANGE = (0.0, 12.0)

DNI_M_LEVELS = [1, 2, 3, 4, 5, 6, 8, 10]
# GHI/I0 約與 cosθz ≈ 1/m 成正比 → m 取 1/m 約等間隔的值，等高線在圖上才會平均分布
GHI_M_LEVELS = [0.7, 0.8, 1, 1.2, 1.5, 2, 3, 5]
GHI_TL_YLIM = (0.0, 0.3)                  # m=3 時 GHI/I0 只在 0.08~0.26；用 0~1 會擠成一條

FIGSIZE, DPI = (9, 6.4), 150              # 1350 x 960 px
OUT = "figures"


def coeffs(h):
    fh1 = np.exp(-h / 8000.0)
    fh2 = np.exp(-h / 1250.0)
    cg1 = 5.09e-05 * h + 0.868
    cg2 = 3.92e-05 * h + 0.0387
    return cg1, cg2, fh1, fh2


def b_of_h(h):
    return 0.664 + 0.163 / np.exp(-h / 8000.0)


def am_rel(z):
    return atmosphere.get_relative_airmass(z, model="kastenyoung1989")


def zenith_for_am_abs(m_abs, h):
    """視天頂角 θz，使 airmass_absolute(θz, h) = m_abs。"""
    target = m_abs * P0 / atmosphere.alt2pres(h)
    return brentq(lambda z: am_rel(z) - target, 0.0, 89.999, xtol=1e-12)


def _label_positions(levels, val, y, xs):
    """每條等高線的標籤放在 xs 中第一個有這條線（且離上限有點距離）的海拔，避免壓到邊框或虛線。"""
    pos = []
    for lv in levels:
        for x in xs:
            j = int(np.argmin(abs(H - x)))
            col = val[:, j]
            ok = np.isfinite(col)
            if ok.any() and 1.05 * col[ok].min() <= lv <= col[ok].max():
                pos.append((H[j], float(np.interp(lv, col[ok][::-1], y[ok][::-1]))))
                break
    return pos


def heatmap(fname, y, val, vrange, levels, var, cbar_label, title, ylabel,
            y_top, top_label, ylim, label_xs):
    """共用版式：jet 熱圖 + 黑色等高線（標籤「TL = 2」「m = 1」）+ 上限虛線。"""
    hh, yy = np.meshgrid(H, y)
    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    pc = ax.pcolormesh(hh, yy, np.ma.masked_outside(np.ma.masked_invalid(val), *vrange),
                       cmap="jet", vmin=vrange[0], vmax=vrange[1], shading="auto",
                       rasterized=True)
    cs = ax.contour(hh, yy, val, levels=levels, colors="k", linewidths=1)
    ax.clabel(cs, fmt=lambda v: f"{var} = {v:g}", fontsize=10, inline_spacing=5,
              manual=_label_positions(levels, val, y, label_xs))
    ax.plot(H, y_top, "k--", lw=1, label=top_label)
    fig.colorbar(pc, ax=ax, label=cbar_label)
    ax.set_xlim(H[0], H[-1])
    ax.set_ylim(*ylim)
    ax.set_xlabel("海拔 h (m)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


# ---------------------------------------------------------------- DNI
def dni_tl_at_fixed_m():
    y = np.linspace(0.0, 1.0, 1001)
    b = b_of_h(H)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        tl = 1.0 - np.log(y[:, None] / b) / (0.09 * M_FIXED)
    tl = np.where(np.isfinite(tl), tl, np.nan)
    heatmap("dni_TL_at_m3.png", y, tl, TL_RANGE, TL_LEVELS, "TL", "Linke 濁度 TL",
            f"m = {M_FIXED:g} 時反算 TL（Ineichen-Perez）", "DNI / I$_0$",
            b_of_h(H), "上限 b(h)（無衰減）", (0.0, 1.0), [1500])
    return y, tl


def dni_m_at_fixed_tl():
    y = np.linspace(0.0, 1.0, 1001)
    b = b_of_h(H)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = -np.log(y[:, None] / b) / (0.09 * (TL_FIXED - 1))
    m = np.where(np.isfinite(m), m, np.nan)
    heatmap("dni_m_at_TL3.png", y, m, M_RANGE, DNI_M_LEVELS, "m", "大氣質量 m",
            f"TL = {TL_FIXED:g} 時反算 m（Ineichen-Perez）", "DNI / I$_0$",
            b_of_h(H), "上限 b(h)（無衰減）", (0.0, 1.0), [1500])
    return y, m


# ---------------------------------------------------------------- GHI
def ghi_tl_at_fixed_m():
    y = np.linspace(GHI_TL_YLIM[0], GHI_TL_YLIM[1], 601)
    hh, yy = np.meshgrid(H, y)
    cg1, cg2, fh1, fh2 = coeffs(hh)
    z = np.array([zenith_for_am_abs(M_FIXED, h) for h in H])
    mu = np.cos(np.radians(z))[None, :]
    with np.errstate(divide="ignore"):
        tl = 1.0 + (-np.log(yy / (cg1 * mu)) / (cg2 * M_FIXED) - fh1) / fh2
    tl = np.where(np.isfinite(tl), tl, np.nan)

    # 上限：TL = 1（乾淨乾燥大氣，只剩 Rayleigh 散射）
    c1, c2, f1, _ = coeffs(H)
    y_top = c1 * np.cos(np.radians(z)) * np.exp(-c2 * M_FIXED * f1)
    heatmap("ghi_TL_at_m3.png", y, tl, TL_RANGE, TL_LEVELS, "TL", "Linke 濁度 TL",
            f"m = {M_FIXED:g} 時反算 TL（Ineichen-Perez）", "GHI / I$_0$",
            y_top, "上限 TL = 1（乾淨乾燥大氣）", GHI_TL_YLIM, [1500])
    return y, tl, z


def ghi_m_at_fixed_tl():
    y = np.linspace(0.0, 1.0, 1001)
    z_grid = np.linspace(0.0, 89.99, 400001)
    amr = am_rel(z_grid)
    mu = np.cos(np.radians(z_grid))
    m_map = np.full((y.size, H.size), np.nan)
    y_top = np.empty(H.size)
    for j, h in enumerate(H):
        cg1, cg2, fh1, fh2 = coeffs(h)
        m_abs = amr * atmosphere.alt2pres(h) / P0
        y_of_z = cg1 * mu * np.exp(-cg2 * m_abs * (fh1 + fh2 * (TL_FIXED - 1)))
        y_top[j] = y_of_z[0]                     # 上限：太陽在天頂（θz = 0°）
        # y_of_z 隨 θz 單調遞減 → 反轉後內插；超過天頂的 y 無解 → NaN
        m_map[:, j] = np.interp(y, y_of_z[::-1], m_abs[::-1],
                                left=np.nan, right=np.nan)
    heatmap("ghi_m_at_TL3.png", y, m_map, M_RANGE, GHI_M_LEVELS, "m", "大氣質量 m",
            f"TL = {TL_FIXED:g} 時反算 m（Ineichen-Perez）", "GHI / I$_0$",
            y_top, "上限：太陽在天頂（θz = 0°）", (0.0, 1.0), [2000, 3000, 3700])
    return y, m_map


# ---------------------------------------------------------------- 驗算
def _line_y(val, y, j, level):
    ok = np.isfinite(val[:, j])
    return np.interp(level, val[ok, j][::-1], y[ok][::-1])


def check(dni_tl, dni_m, ghi_tl, ghi_m):
    rng = np.random.default_rng(0)

    # GHI：隨機格點代回 pvlib.clearsky.ineichen
    y1, tl, z1 = ghi_tl
    err = []
    for _ in range(400):
        j, i = rng.integers(H.size), rng.integers(y1.size)
        if TL_RANGE[0] <= tl[i, j] <= TL_RANGE[1]:
            out = clearsky.ineichen(z1[j], M_FIXED, tl[i, j], altitude=H[j], dni_extra=1.0)
            err.append(abs(out["ghi"] - y1[i]))
    print(f"GHI TL 圖代回 pvlib：{len(err)} 點，最大誤差 {max(err):.2e}")
    y2, m_map = ghi_m
    err = []
    for _ in range(400):
        j, i = rng.integers(H.size), rng.integers(y2.size)
        m = m_map[i, j]
        if np.isfinite(m) and M_RANGE[0] <= m <= M_RANGE[1]:
            z = zenith_for_am_abs(m, H[j])
            out = clearsky.ineichen(z, m, TL_FIXED, altitude=H[j], dni_extra=1.0)
            err.append(abs(out["ghi"] - y2[i]))
    print(f"GHI m 圖代回 pvlib：{len(err)} 點，最大誤差 {max(err):.2e}")

    # DNI：與 DNI 原圖讀到的值對照；並正向代回 Eq. 8
    y3, tl3 = dni_tl
    y4, m4 = dni_m
    print(f"DNI b(0)={b_of_h(0):.3f}, b(4000)={b_of_h(4000):.3f}；"
          f"m=1 線 @h=0: {_line_y(m4, y4, 0, 1):.3f}；TL=2 線 @h=0: {_line_y(tl3, y3, 0, 2):.3f}")
    jj = rng.integers(H.size, size=300)
    ii = rng.integers(y3.size, size=300)
    ok = np.isfinite(tl3[ii, jj])
    fwd = b_of_h(H[jj]) * np.exp(-0.09 * M_FIXED * (tl3[ii, jj] - 1))
    print(f"DNI TL 圖正向代回：最大誤差 {np.max(abs(fwd[ok] - y3[ii][ok])):.2e}")

    # 交叉檢查：同一種輻照，TL=3 線（m=3 圖）與 m=3 線（TL=3 圖）應該是同一條
    for name, (ya, va), (yb, vb) in [("DNI", (y3, tl3), (y4, m4)),
                                     ("GHI", (y1, tl), (y2, m_map))]:
        diffs = [abs(_line_y(va, ya, j, 3.0) - _line_y(vb, yb, j, 3.0))
                 for j in range(0, H.size, 50)]
        print(f"{name}: TL=3 線與 m=3 線最大差 {max(diffs):.1e}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    dni_tl = dni_tl_at_fixed_m()
    dni_m = dni_m_at_fixed_tl()
    ghi_tl = ghi_tl_at_fixed_m()
    ghi_m = ghi_m_at_fixed_tl()
    check(dni_tl, dni_m, ghi_tl, ghi_m)
