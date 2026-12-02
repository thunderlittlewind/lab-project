"""
Ineichen 晴空模型反推熱圖（GHI 版；pvlib 0.16.1 的公式）

    GHI / I0 = cg1 * cos(θz) * exp[-cg2 * m * (fh1 + fh2 * (TL - 1))]

    fh1 = exp(-h/8000), fh2 = exp(-h/1250)
    cg1 = 5.09e-5*h + 0.868, cg2 = 3.92e-5*h + 0.0387
    m   = airmass_absolute = airmass_relative(θz, Kasten-Young 1989) * p(h)/101325
    p(h) = pvlib.atmosphere.alt2pres(h)
    perez_enhancement = False（pvlib 預設）

圖 1：m = 3 固定，x = 海拔 h，y = GHI/I0，顏色 = 反算的 TL，等高線 TL = 2,3,4,5,6
圖 2：TL = 3 固定，x = 海拔 h，y = GHI/I0，顏色 = 反算的 m

給定 m 與 h 時，cos(θz) 不是自由變數：它就是讓 Kasten-Young 氣團量
乘上 p(h)/p0 等於 m 的那個視天頂角（與 pvlib get_clearsky 的計算鏈一致）。
版式比照 DNI 版的兩張圖（標題、軸名、色條名稱與範圍、上限虛線）。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from matplotlib import font_manager
from pvlib import atmosphere, clearsky

# 中文字型：Windows 用微軟正黑體（與 DNI 版相同），其他系統依序找替代字型
_fonts = {f.name for f in font_manager.fontManager.ttflist}
for _name in ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC",
              "WenQuanYi Zen Hei"]:
    if _name in _fonts:
        plt.rcParams["font.family"] = _name
        break
plt.rcParams["axes.unicode_minus"] = False

P0 = 101325.0
H = np.linspace(0, 4000, 401)            # 海拔 (m)

M_FIXED = 3.0                             # 圖 1 的 airmass_absolute
TL_FIXED = 3.0                            # 圖 2 的 Linke turbidity

TL_LEVELS = [2, 3, 4, 5, 6]
TL_RANGE = (1.0, 10.0)                    # 與 DNI 版色條相同
TL_YLIM = (0.0, 0.3)                      # m=3 時 GHI/I0 只在 0.09~0.26；用 0~1 會擠成一條

# GHI/I0 約與 cosθz ≈ 1/m 成正比 → m 取 1/m 約等間隔的值，等高線在圖上才會平均分布
M_LEVELS = [0.7, 0.8, 1, 1.2, 1.5, 2, 3, 5]
M_RANGE = (0.0, 12.0)                     # 與 DNI 版色條相同
M_YLIM = (0.0, 1.0)

FIGSIZE, DPI = (9, 6.4), 150              # 1350 x 960 px，與 DNI 版相同
YLABEL = "GHI / I$_0$"


def coeffs(h):
    fh1 = np.exp(-h / 8000.0)
    fh2 = np.exp(-h / 1250.0)
    cg1 = 5.09e-05 * h + 0.868
    cg2 = 3.92e-05 * h + 0.0387
    return cg1, cg2, fh1, fh2


def am_rel(z):
    return atmosphere.get_relative_airmass(z, model="kastenyoung1989")


def am_abs(z, h):
    return am_rel(z) * atmosphere.alt2pres(h) / P0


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


def _style(ax, fig, pc, cs, title, cbar_label, ylim, label_pos):
    ax.clabel(cs, fmt="%g", fontsize=10, inline_spacing=5, manual=label_pos)
    fig.colorbar(pc, ax=ax, label=cbar_label)
    ax.set_xlim(H[0], H[-1])
    ax.set_ylim(*ylim)
    ax.set_xlabel("海拔 h (m)")
    ax.set_ylabel(YLABEL)
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()


def fig_tl_at_fixed_m():
    """圖 1：m 固定，反算 TL(h, GHI/I0)。"""
    y = np.linspace(TL_YLIM[0], TL_YLIM[1], 601)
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

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    pc = ax.pcolormesh(hh, yy, np.ma.masked_outside(tl, *TL_RANGE), cmap="jet",
                       vmin=TL_RANGE[0], vmax=TL_RANGE[1], shading="auto",
                       rasterized=True)
    cs = ax.contour(hh, yy, tl, levels=TL_LEVELS, colors="k", linewidths=1)
    ax.plot(H, y_top, "k--", lw=1, label="上限 TL = 1（乾淨乾燥大氣）")
    _style(ax, fig, pc, cs, f"m = {M_FIXED:g} 時反算 TL（Ineichen-Perez）",
           "Linke 濁度 TL", TL_YLIM,
           _label_positions(TL_LEVELS, tl, y, [1500]))
    fig.savefig("figures/heatmap_TL_m3.png")
    plt.close(fig)
    return y, tl, z


def fig_m_at_fixed_tl():
    """圖 2：TL 固定，反算 m(h, GHI/I0)。"""
    y = np.linspace(M_YLIM[0], M_YLIM[1], 1001)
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
    hh, yy = np.meshgrid(H, y)

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    pc = ax.pcolormesh(hh, yy, np.ma.masked_outside(np.ma.masked_invalid(m_map),
                                                    *M_RANGE),
                       cmap="jet", vmin=M_RANGE[0], vmax=M_RANGE[1],
                       shading="auto", rasterized=True)
    cs = ax.contour(hh, yy, m_map, levels=M_LEVELS, colors="k", linewidths=1)
    ax.plot(H, y_top, "k--", lw=1, label="上限：太陽在天頂（θz = 0°）")
    _style(ax, fig, pc, cs, f"TL = {TL_FIXED:g} 時反算 m（Ineichen-Perez）",
           "大氣質量 m", M_YLIM,
           _label_positions(M_LEVELS, m_map, y, [2000, 3000, 3700]))
    fig.savefig("figures/heatmap_m_TL3.png")
    plt.close(fig)
    return y, m_map


def check(y1, tl, z1, y2, m_map):
    """用 pvlib.clearsky.ineichen 正向代回，確認反算正確。"""
    rng = np.random.default_rng(0)
    err = []
    for _ in range(400):
        j, i = rng.integers(H.size), rng.integers(y1.size)
        if not (TL_RANGE[0] <= tl[i, j] <= TL_RANGE[1]):
            continue
        out = clearsky.ineichen(z1[j], M_FIXED, tl[i, j], altitude=H[j],
                                dni_extra=1.0)
        err.append(abs(out["ghi"] - y1[i]))
    print(f"圖1 代回 pvlib：{len(err)} 點，最大誤差 {max(err):.2e}")

    err = []
    for _ in range(400):
        j, i = rng.integers(H.size), rng.integers(y2.size)
        m = m_map[i, j]
        if np.isnan(m) or not (M_RANGE[0] <= m <= M_RANGE[1]):
            continue
        z = zenith_for_am_abs(m, H[j])
        out = clearsky.ineichen(z, m, TL_FIXED, altitude=H[j], dni_extra=1.0)
        err.append(abs(out["ghi"] - y2[i]))
    print(f"圖2 代回 pvlib：{len(err)} 點，最大誤差 {max(err):.2e}")

    # 交叉檢查：圖1 的 TL=3 線 與 圖2 的 m=3 線 應該是同一條
    for h in [0, 2000, 4000]:
        j = int(np.argmin(abs(H - h)))
        ok1 = np.isfinite(tl[:, j])
        y_a = np.interp(3.0, tl[ok1, j][::-1], y1[ok1][::-1])
        ok2 = np.isfinite(m_map[:, j])
        y_b = np.interp(3.0, m_map[ok2, j][::-1], y2[ok2][::-1])
        print(f"  h={h:4d} m: TL=3 線 y={y_a:.5f}，m=3 線 y={y_b:.5f}，"
              f"θz={z1[j]:.2f}°")


if __name__ == "__main__":
    import os
    os.makedirs("figures", exist_ok=True)
    y1, tl, z1 = fig_tl_at_fixed_m()
    y2, m_map = fig_m_at_fixed_tl()
    check(y1, tl, z1, y2, m_map)
