"""
Ineichen 晴空模型反推熱圖（pvlib 0.16.1 的公式）

    GHI / I0 = cg1 * cos(θz) * exp[-cg2 * m * (fh1 + fh2 * (TL - 1))]

    fh1 = exp(-h/8000), fh2 = exp(-h/1250)
    cg1 = 5.09e-5*h + 0.868, cg2 = 3.92e-5*h + 0.0387
    m   = airmass_absolute = airmass_relative(θz, Kasten-Young 1989) * p(h)/101325
    p(h) = pvlib.atmosphere.alt2pres(h)
    perez_enhancement = False（pvlib 預設）

圖 1：m = 3 固定，x = 海拔 h，y = GHI/I0，顏色 = 反推的 TL，等高線 TL = 2,3,4,5,6
圖 2：TL = 3 固定，x = 海拔 h，y = GHI/I0，顏色 = 反推的 m

給定 m 與 h 時，cos(θz) 不是自由變數：它就是讓 Kasten-Young 氣團量
乘上 p(h)/p0 等於 m 的那個視天頂角（與 pvlib get_clearsky 的計算鏈一致）。
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from matplotlib import font_manager
from matplotlib.colors import LogNorm
from pvlib import atmosphere, clearsky

# 中文字型：直接設 font.family（中文與 $數學式$ 混在同一字串時才不會缺字）
_fonts = {f.name for f in font_manager.fontManager.ttflist}
for _name in ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC",
              "WenQuanYi Zen Hei"]:
    if _name in _fonts:
        plt.rcParams["font.family"] = _name
        break
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False

P0 = 101325.0
H = np.linspace(0, 4000, 401)            # 海拔 (m)

M_FIXED = 3.0                             # 圖 1 的 airmass_absolute
TL_FIXED = 3.0                            # 圖 2 的 Linke turbidity
TL_LEVELS = [2, 3, 4, 5, 6]
TL_RANGE = (1.0, 8.0)                     # TL<1 比純淨乾燥大氣還清澈（不可能）；pvlib 查表最大 7.65
# GHI/I0 約與 cosθz ≈ 1/m 成正比 → m 取 1/m 約等間隔的值，等高線在圖上才會平均分布
M_LEVELS = [0.7, 0.8, 1, 1.2, 1.5, 2, 3, 5]

FORMULA = (r"$\mathrm{GHI}/I_0 = c_{g1}\,\cos\theta_z\,"
           r"\exp[-c_{g2}\,m\,(f_{h1}+f_{h2}(T_L-1))]$")


def coeffs(h):
    fh1 = np.exp(-h / 8000.0)
    fh2 = np.exp(-h / 1250.0)
    cg1 = 5.09e-05 * h + 0.868
    cg2 = 3.92e-05 * h + 0.0387
    return cg1, cg2, fh1, fh2


def am_rel(z):
    return atmosphere.get_relative_airmass(z, model="kastenyoung1989")


def zenith_for_am_abs(m_abs, h):
    """視天頂角 θz，使 airmass_absolute(θz, h) = m_abs。"""
    target = m_abs * P0 / atmosphere.alt2pres(h)
    return brentq(lambda z: am_rel(z) - target, 0.0, 89.999, xtol=1e-12)


def fig_tl_at_fixed_m():
    """圖 1：m 固定，反推 TL(h, GHI/I0)。"""
    y = np.linspace(0.10, 0.27, 501)
    hh, yy = np.meshgrid(H, y)
    cg1, cg2, fh1, fh2 = coeffs(hh)
    z = np.array([zenith_for_am_abs(M_FIXED, h) for h in H])
    mu = np.cos(np.radians(z))[None, :]
    tl = 1.0 + (-np.log(yy / (cg1 * mu)) / (cg2 * M_FIXED) - fh1) / fh2
    tl_masked = np.ma.masked_outside(tl, *TL_RANGE)

    fig, ax = plt.subplots(figsize=(8.5, 6.2), dpi=200)
    cmap = plt.get_cmap("jet").copy()
    cmap.set_bad("#e6e6e6")
    pc = ax.pcolormesh(hh, yy, tl_masked, cmap=cmap, shading="auto",
                       vmin=TL_RANGE[0], vmax=TL_RANGE[1], rasterized=True)
    cs = ax.contour(hh, yy, tl, levels=TL_LEVELS, colors="k", linewidths=1.2)
    ax.clabel(cs, fmt=lambda v: f"$T_L$={v:g}", fontsize=9, inline_spacing=6)
    cb = fig.colorbar(pc, ax=ax, pad=0.02)
    cb.set_label(r"Linke 混濁因子 $T_L$", fontsize=12)

    ax.text(0.98, 0.96, r"$T_L<1$：比純淨乾燥大氣還亮（不可能）",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#555")
    ax.text(0.98, 0.03, r"$T_L>8$：超出 pvlib 查表範圍（最大 7.65）",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color="#555")

    ax.set_xlabel("海拔 h (m)", fontsize=12)
    ax.set_ylabel(r"GHI / $I_0$", fontsize=12)
    ax.set_title(f"Ineichen 晴空模型：m = {M_FIXED:g}（airmass_absolute）時的 $T_L$\n"
                 + FORMULA, fontsize=12)
    ax2 = ax.secondary_xaxis("top", functions=(lambda x: x, lambda x: x))
    ax2.set_xticks([0, 1000, 2000, 3000, 4000])
    ax2.set_xticklabels([f"θz={zenith_for_am_abs(M_FIXED, h):.1f}°"
                         for h in [0, 1000, 2000, 3000, 4000]], fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/heatmap_TL_m3.png")
    plt.close(fig)
    return y, tl, z


def fig_m_at_fixed_tl():
    """圖 2：TL 固定，反推 m(h, GHI/I0)。"""
    y = np.linspace(0.03, 1.00, 971)
    z_grid = np.linspace(0.0, 89.99, 400001)
    amr = am_rel(z_grid)
    mu = np.cos(np.radians(z_grid))
    m_map = np.full((y.size, H.size), np.nan)
    for j, h in enumerate(H):
        cg1, cg2, fh1, fh2 = coeffs(h)
        m_abs = amr * atmosphere.alt2pres(h) / P0
        y_of_z = cg1 * mu * np.exp(-cg2 * m_abs * (fh1 + fh2 * (TL_FIXED - 1)))
        # y_of_z 隨 θz 單調遞減 → 反轉後內插；超過天頂（θz=0）的 y 無解 → NaN
        m_map[:, j] = np.interp(y, y_of_z[::-1], m_abs[::-1],
                                left=np.nan, right=np.nan)
    hh, yy = np.meshgrid(H, y)
    m_masked = np.ma.masked_invalid(m_map)

    fig, ax = plt.subplots(figsize=(8.5, 6.2), dpi=200)
    cmap = plt.get_cmap("jet").copy()
    cmap.set_bad("#e6e6e6")
    # m 大多集中在 0.6~2，線性色階幾乎全藍 → 用對數色階讓顏色分得開
    norm = LogNorm(vmin=0.6, vmax=float(np.ceil(np.nanmax(m_map))))
    pc = ax.pcolormesh(hh, yy, m_masked, cmap=cmap, shading="auto",
                       norm=norm, rasterized=True)
    cs = ax.contour(hh, yy, m_map, levels=M_LEVELS, colors="k", linewidths=1.2)
    ax.clabel(cs, fmt=lambda v: f"m={v:g}", fontsize=9, inline_spacing=6)
    cb = fig.colorbar(pc, ax=ax, pad=0.02)
    ticks = [t for t in M_LEVELS + [10] if t <= norm.vmax]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t:g}" for t in ticks])
    cb.minorticks_off()
    cb.add_lines(cs)
    cb.set_label("絕對氣團量 m（airmass_absolute，對數色階）", fontsize=12)

    ax.text(0.03, 0.96, "太陽已在天頂仍達不到（無解）",
            transform=ax.transAxes, ha="left", va="top", fontsize=9, color="#555")

    ax.set_xlabel("海拔 h (m)", fontsize=12)
    ax.set_ylabel(r"GHI / $I_0$", fontsize=12)
    ax.set_title(f"Ineichen 晴空模型：$T_L$ = {TL_FIXED:g} 時的 m\n" + FORMULA,
                 fontsize=12)
    fig.tight_layout()
    fig.savefig("figures/heatmap_m_TL3.png")
    plt.close(fig)
    return y, m_map


def check(y1, tl, z1, y2, m_map):
    """用 pvlib.clearsky.ineichen 正向代回，確認反推正確。"""
    rng = np.random.default_rng(0)
    err = []
    for _ in range(300):
        j = rng.integers(H.size)
        i = rng.integers(y1.size)
        if not (TL_RANGE[0] <= tl[i, j] <= TL_RANGE[1]):
            continue
        out = clearsky.ineichen(z1[j], M_FIXED, tl[i, j], altitude=H[j],
                                dni_extra=1.0)
        err.append(abs(out["ghi"] - y1[i]))
    print(f"圖1 代回 pvlib：{len(err)} 點，最大誤差 {max(err):.2e}")

    err = []
    for _ in range(300):
        j = rng.integers(H.size)
        i = rng.integers(y2.size)
        m = m_map[i, j]
        if np.isnan(m):
            continue
        z = zenith_for_am_abs(m, H[j])
        out = clearsky.ineichen(z, m, TL_FIXED, altitude=H[j], dni_extra=1.0)
        err.append(abs(out["ghi"] - y2[i]))
    print(f"圖2 代回 pvlib：{len(err)} 點，最大誤差 {max(err):.2e}")

    # 交叉檢查：圖1 的 TL=3 線 與 圖2 的 m=3 線 應該是同一條
    for h in [0, 1000, 2000, 3000, 4000]:
        j = int(np.argmin(abs(H - h)))
        y_a = np.interp(3.0, tl[::-1, j], y1[::-1])
        col = m_map[:, j]
        ok = ~np.isnan(col)
        y_b = np.interp(3.0, col[ok][::-1], y2[ok][::-1])
        print(f"  h={h:4d} m: TL=3 線 y={y_a:.5f}，m=3 線 y={y_b:.5f}，"
              f"θz={z1[j]:.2f}°")


if __name__ == "__main__":
    import os
    os.makedirs("figures", exist_ok=True)
    y1, tl, z1 = fig_tl_at_fixed_m()
    y2, m_map = fig_m_at_fixed_tl()
    check(y1, tl, z1, y2, m_map)
