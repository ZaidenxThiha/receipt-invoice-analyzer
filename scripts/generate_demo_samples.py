"""Generate realistic Vietnamese & English receipt images for data/real_samples/."""

from __future__ import annotations

import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _load_unicode_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a TrueType font with full Vietnamese diacritic support."""
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Supplemental/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Courier New.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _load_mono_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Courier New.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _render_thermal_receipt(
    merchant: str,
    subtitle_lines: list[str],
    meta_lines: list[tuple[str, str]],
    items: list[tuple[str, str, str]],
    totals: list[tuple[str, str, bool]],
    footer_lines: list[str],
    use_unicode_sans: bool = False,
    seed: int = 42,
) -> Image.Image:
    """Render a realistic thermal receipt photo on a warm desk surface."""
    rng = random.Random(seed)
    w, h = 640, 960
    paper_margin_x = 58
    paper_margin_y = 44

    # Subtle neutral tabletop background
    bg = np.full((h, w, 3), (226, 229, 234), dtype=np.float32)
    noise = np.random.default_rng(seed).normal(0, 2.2, size=(h, w, 3))
    bg = np.clip(bg + noise, 0, 255).astype(np.uint8)
    canvas = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(canvas)

    # Soft drop shadow under receipt paper
    px1, py1 = paper_margin_x, paper_margin_y
    px2, py2 = w - paper_margin_x, h - paper_margin_y
    draw.rectangle([px1 + 8, py1 + 10, px2 + 8, py2 + 10], fill=(196, 200, 208))
    # Slightly off-white thermal paper
    draw.rectangle([px1, py1, px2, py2], fill=(252, 251, 248), outline=(215, 215, 212), width=1)

    font_fn = _load_unicode_font if use_unicode_sans else _load_mono_font
    f_title = _load_unicode_font(30, bold=True)
    f_sub = font_fn(17, bold=False)
    f_body = font_fn(18, bold=False)
    f_bold = font_fn(19, bold=True)
    f_total = _load_unicode_font(23, bold=True)
    f_small = font_fn(15, bold=False)

    ink = (28, 30, 34)
    muted = (90, 95, 102)
    left = px1 + 30
    right = px2 - 30
    center = (px1 + px2) // 2
    y = py1 + 36

    # Header
    tb = draw.textbbox((0, 0), merchant, font=f_title)
    draw.text((center - (tb[2] - tb[0]) // 2, y), merchant, fill=ink, font=f_title)
    y += 42

    for line in subtitle_lines:
        tb = draw.textbbox((0, 0), line, font=f_sub)
        draw.text((center - (tb[2] - tb[0]) // 2, y), line, fill=muted, font=f_sub)
        y += 24

    y += 8
    draw.line([(left, y), (right, y)], fill=(170, 175, 182), width=1)
    y += 16

    # Metadata rows
    for k, v in meta_lines:
        draw.text((left, y), k, fill=muted, font=f_small)
        vb = draw.textbbox((0, 0), v, font=f_small)
        draw.text((right - (vb[2] - vb[0]), y), v, fill=ink, font=f_small)
        y += 24

    y += 6
    draw.line([(left, y), (right, y)], fill=(170, 175, 182), width=1)
    y += 14

    # Table header
    draw.text((left, y), "ITEM" if not use_unicode_sans else "MÓN / SẢN PHẨM", fill=muted, font=f_small)
    draw.text((left + 280, y), "QTY" if not use_unicode_sans else "SL", fill=muted, font=f_small)
    amt_hdr = "AMOUNT" if not use_unicode_sans else "THÀNH TIỀN"
    ab = draw.textbbox((0, 0), amt_hdr, font=f_small)
    draw.text((right - (ab[2] - ab[0]), y), amt_hdr, fill=muted, font=f_small)
    y += 26
    draw.line([(left, y), (right, y)], fill=(200, 204, 210), width=1)
    y += 14

    # Items
    for name, qty_txt, price_txt in items:
        draw.text((left, y), name, fill=ink, font=f_body)
        draw.text((left + 282, y), qty_txt, fill=ink, font=f_body)
        pb = draw.textbbox((0, 0), price_txt, font=f_body)
        draw.text((right - (pb[2] - pb[0]), y), price_txt, fill=ink, font=f_body)
        y += 32

    y += 10
    draw.line([(left, y), (right, y)], fill=(150, 155, 162), width=2)
    y += 18

    # Summary / Totals
    for label, amount, is_grand in totals:
        lf = f_total if is_grand else f_bold
        vf = f_total if is_grand else f_body
        if is_grand:
            y += 4
            draw.line([(left, y - 6), (right, y - 6)], fill=(185, 190, 196), width=1)
            y += 6
        draw.text((left, y), label, fill=ink, font=lf)
        vb = draw.textbbox((0, 0), amount, font=vf)
        draw.text((right - (vb[2] - vb[0]), y), amount, fill=ink, font=vf)
        y += 38 if is_grand else 30

    y += 16
    draw.line([(left, y), (right, y)], fill=(190, 194, 200), width=1)
    y += 18

    for fl in footer_lines:
        fb = draw.textbbox((0, 0), fl, font=f_small)
        draw.text((center - (fb[2] - fb[0]) // 2, y), fl, fill=muted, font=f_small)
        y += 22

    # Simple barcode at bottom for realism
    y += 14
    if y + 55 < py2 - 15:
        bx = left + 55
        while bx < right - 55:
            bar_w = rng.choice([2, 3, 4, 6])
            if rng.random() > 0.35:
                draw.rectangle([bx, y, bx + bar_w, y + 48], fill=(35, 38, 42))
            bx += bar_w + rng.choice([2, 3, 4])

    # Slight optical softening like a real smartphone camera photo
    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=0.35))
    return canvas


def generate_samples(output_dir: Path | None = None) -> list[Path]:
    out = output_dir or (PROJECT_ROOT / "data" / "real_samples")
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Vietnamese Coffee Shop Receipt (Exact Match, VAT 8%)
    img1 = _render_thermal_receipt(
        merchant="HIGHLANDS COFFEE",
        subtitle_lines=[
            "72 Lê Thánh Tôn, Quận 1, TP.HCM",
            "HÓA ĐƠN BÁN HÀNG / SALES RECEIPT",
        ],
        meta_lines=[
            ("Ngày / Date:", "14/04/2026 09:42"),
            ("Số HĐ / Bill:", "HC-20260414-0182"),
            ("Thu ngân:", "Nguyễn Minh Anh"),
        ],
        items=[
            ("Phin Sữa Đá (L)", "2", "90.000đ"),
            ("Trà Sen Vàng (M)", "1", "55.000đ"),
            ("Bánh Mì Gà Xé", "1", "35.000đ"),
            ("Freeze Trà Xanh (M)", "1", "65.000đ"),
        ],
        totals=[
            ("Tạm tính (Subtotal):", "245.000đ", False),
            ("Thuế VAT (8%):", "19.600đ", False),
            ("TỔNG CỘNG:", "264.600đ", True),
        ],
        footer_lines=[
            "Thanh toán: VietQR / Chuyển khoản",
            "Cảm ơn quý khách và hẹn gặp lại!",
        ],
        use_unicode_sans=True,
        seed=101,
    )
    p1 = out / "01_vn_highlands_coffee.png"
    img1.save(p1)
    saved.append(p1)

    # 2. English Bistro Receipt (Exact Match, USD + Sales Tax)
    img2 = _render_thermal_receipt(
        merchant="BLUE BOTTLE BISTRO",
        subtitle_lines=[
            "66 Mint St, San Francisco, CA 94103",
            "Tel: (415) 555-0194",
        ],
        meta_lines=[
            ("Date:", "2026-04-12 13:15"),
            ("Order #:", "BB-4829"),
            ("Server:", "Alex M."),
        ],
        items=[
            ("New Orleans Iced Coffee", "2", "$11.50"),
            ("Avocado Sourdough Toast", "1", "$14.00"),
            ("Almond Croissant", "2", "$11.00"),
            ("Matcha Oat Latte", "1", "$6.50"),
        ],
        totals=[
            ("Subtotal", "$43.00", False),
            ("CA Sales Tax (8.5%)", "$3.66", False),
            ("TOTAL", "$46.66", True),
        ],
        footer_lines=[
            "Payment: Visa **** 4821",
            "Thank you for dining with us!",
        ],
        use_unicode_sans=False,
        seed=202,
    )
    p2 = out / "02_en_blue_bottle_bistro.png"
    img2.save(p2)
    saved.append(p2)

    # 3. Vietnamese Supermarket Receipt (VND + Member Discount + VAT)
    img3 = _render_thermal_receipt(
        merchant="WINMART+ SAIGON",
        subtitle_lines=[
            "208 Nguyễn Hữu Cảnh, Bình Thạnh, TP.HCM",
            "HÓA ĐƠN GTGT (BẢN THỂ HIỆN)",
        ],
        meta_lines=[
            ("Ngày:", "15/04/2026 18:24"),
            ("Mã GD:", "WM-883920"),
            ("Khách hàng:", "Thành viên WiN"),
        ],
        items=[
            ("Sữa tươi TH True Milk 1L", "2", "76.000đ"),
            ("Gạo ST25 Ông Cua 5kg", "1", "195.000đ"),
            ("Trứng gà sạch Ba Huân", "1", "34.000đ"),
            ("Dầu ăn Simply 1L", "1", "65.000đ"),
        ],
        totals=[
            ("Tạm tính:", "370.000đ", False),
            ("Giảm giá WiN:", "-20.000đ", False),
            ("Thuế VAT (8%):", "28.000đ", False),
            ("TỔNG THANH TOÁN:", "378.000đ", True),
        ],
        footer_lines=[
            "Thanh toán: Thẻ Napas / MoMo",
            "Hotline CSKH: 024 710 66866",
        ],
        use_unicode_sans=True,
        seed=303,
    )
    p3 = out / "03_vn_winmart_supermarket.png"
    img3.save(p3)
    saved.append(p3)

    # 4. English Invoice with Intentional Arithmetic Discrepancy (Demoing Red MISMATCH Alert!)
    img4 = _render_thermal_receipt(
        merchant="METRO TECH SUPPLIES",
        subtitle_lines=[
            "410 Market Street, Suite 210, Seattle, WA",
            "INVOICE #MT-9041 (AUDIT DEMO)",
        ],
        meta_lines=[
            ("Invoice Date:", "2026-04-10"),
            ("Cashier:", "POS-04"),
            ("Currency:", "USD"),
        ],
        items=[
            ("USB-C GaN Charger 65W", "1", "$39.00"),
            ("Braided USB-C Cable 2m", "2", "$24.00"),
            ("Laptop Sleeve 14-inch", "1", "$29.00"),
        ],
        totals=[
            ("Subtotal", "$92.00", False),
            ("Sales Tax (10%)", "$9.20", False),
            ("GRAND TOTAL", "$106.20", True),  # Intentional +$5.00 error (should be $101.20)
        ],
        footer_lines=[
            "Payment: Corporate Card",
            "Note: Contains intentional $5.00 billing error",
        ],
        use_unicode_sans=False,
        seed=404,
    )
    p4 = out / "04_en_audit_mismatch_demo.png"
    img4.save(p4)
    saved.append(p4)

    return saved


if __name__ == "__main__":
    paths = generate_samples()
    print(f"Generated {len(paths)} sample receipts:")
    for p in paths:
        print(f"  - {p}")
