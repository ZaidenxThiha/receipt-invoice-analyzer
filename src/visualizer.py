"""Visual grounding renderer: draws crisp color-coded bounding boxes on receipt images."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageDraw, ImageFont

from src.schema import ReceiptExtraction


@dataclass(frozen=True)
class FieldStyle:
    key: str
    label: str
    hex_color: str
    rgb: tuple[int, int, int]


FIELD_STYLES: dict[str, FieldStyle] = {
    "merchant": FieldStyle("merchant", "Merchant", "#2563EB", (37, 99, 235)),
    "date": FieldStyle("date", "Date", "#0D9488", (13, 148, 136)),
    "subtotal": FieldStyle("subtotal", "Subtotal", "#D97706", (217, 119, 6)),
    "tax": FieldStyle("tax", "Tax / VAT", "#7C3AED", (124, 58, 237)),
    "discount": FieldStyle("discount", "Discount", "#E11D48", (225, 29, 72)),
    "total": FieldStyle("total", "Total", "#059669", (5, 150, 105)),
}

ITEM_STYLE = FieldStyle("item", "Item", "#64748B", (100, 116, 139))


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType font across macOS / Linux / Windows with fallback."""
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def scale_bbox(
    bbox: list[int] | tuple[int, int, int, int] | None,
    image_size: tuple[int, int],
    coord_space: Literal["auto", "pixel", "normalized_1000"] = "auto",
    source_size: tuple[int, int] | None = None,
) -> tuple[int, int, int, int] | None:
    """Map [x1, y1, x2, y2] safely into target image pixel coordinates."""
    if not bbox or len(bbox) != 4:
        return None

    img_w, img_h = image_size
    if img_w <= 0 or img_h <= 0:
        return None

    x1, y1, x2, y2 = [float(v) for v in bbox]

    if source_size is not None and source_size[0] > 0 and source_size[1] > 0:
        src_w, src_h = source_size
        # If coords exceed source_size but stay <= 1000, the model actually used 0-1000 scale
        if coord_space == "normalized_1000" or (
            coord_space == "auto"
            and max(x1, x2) <= 1000
            and max(y1, y2) <= 1000
            and (max(x1, x2) > src_w * 1.05 or max(y1, y2) > src_h * 1.05)
        ):
            sx, sy = img_w / 1000.0, img_h / 1000.0
        else:
            sx, sy = img_w / float(src_w), img_h / float(src_h)
        x1, x2 = x1 * sx, x2 * sx
        y1, y2 = y1 * sy, y2 * sy
    elif coord_space == "normalized_1000":
        x1, x2 = x1 * img_w / 1000.0, x2 * img_w / 1000.0
        y1, y2 = y1 * img_h / 1000.0, y2 * img_h / 1000.0
    elif coord_space == "auto":
        # Auto-detect [0, 1000] normalized coordinates when they exceed actual pixel dimensions
        if (
            max(x1, x2) <= 1000
            and max(y1, y2) <= 1000
            and (max(x1, x2) > img_w * 1.05 or max(y1, y2) > img_h * 1.05)
        ):
            x1, x2 = x1 * img_w / 1000.0, x2 * img_w / 1000.0
            y1, y2 = y1 * img_h / 1000.0, y2 * img_h / 1000.0

    # Order and clamp to image bounds
    ix1 = max(0, min(img_w - 1, int(round(min(x1, x2)))))
    iy1 = max(0, min(img_h - 1, int(round(min(y1, y2)))))
    ix2 = max(0, min(img_w - 1, int(round(max(x1, x2)))))
    iy2 = max(0, min(img_h - 1, int(round(max(y1, y2)))))

    if ix2 - ix1 < 2 or iy2 - iy1 < 2:
        return None
    return (ix1, iy1, ix2, iy2)


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def draw_grounded_boxes(
    image: Image.Image,
    extraction: ReceiptExtraction,
    coord_space: Literal["auto", "pixel", "normalized_1000"] = "auto",
    source_size: tuple[int, int] | None = None,
    show_values: bool = True,
    show_items: bool = False,
) -> Image.Image:
    """Render color-coded visual grounding overlays onto a copy of ``image``."""
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_overlay = ImageDraw.Draw(overlay)

    img_w, img_h = base.size
    short_side = min(img_w, img_h)
    line_width = max(2, int(round(short_side / 260)))
    font_size = max(12, min(28, int(round(short_side / 36))))
    font = _load_font(font_size)
    pad_x = max(5, font_size // 3)
    pad_y = max(3, font_size // 5)

    annotations: list[tuple[str, str | None, tuple[int, int, int, int], FieldStyle]] = []

    if show_items:
        for idx, item in enumerate(extraction.items, start=1):
            box = scale_bbox(item.bbox_2d, base.size, coord_space=coord_space, source_size=source_size)
            if box:
                annotations.append((f"Item {idx}", item.name, box, ITEM_STYLE))

    for key, field in extraction.grounded_fields().items():
        if not field.value or not field.bbox_2d:
            continue
        box = scale_bbox(field.bbox_2d, base.size, coord_space=coord_space, source_size=source_size)
        if not box:
            continue
        style = FIELD_STYLES.get(key, ITEM_STYLE)
        annotations.append((style.label, field.value, box, style))

    # Draw semi-transparent fills and solid borders first
    for _label, _val, (x1, y1, x2, y2), style in annotations:
        r, g, b = style.rgb
        draw_overlay.rounded_rectangle(
            [x1, y1, x2, y2],
            radius=max(3, line_width + 1),
            fill=(r, g, b, 34),
            outline=(r, g, b, 235),
            width=line_width,
        )

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(composed)

    # Place pill labels with simple vertical collision avoidance
    placed_pills: list[tuple[int, int, int, int]] = []
    for label, value, (x1, y1, x2, y2), style in annotations:
        text = label
        if show_values and value:
            trimmed = value if len(value) <= 22 else f"{value[:20]}…"
            text = f"{label}: {trimmed}"

        text_bbox = draw.textbbox((0, 0), text, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        pill_w = tw + 2 * pad_x
        pill_h = th + 2 * pad_y

        px1 = max(2, min(x1, img_w - pill_w - 2))
        # Prefer above box; fall back to below box if clipped at top
        py1 = y1 - pill_h - 3
        if py1 < 2:
            py1 = min(y2 + 3, img_h - pill_h - 2)

        pill_rect = (px1, py1, px1 + pill_w, py1 + pill_h)
        # Shift slightly if overlapping an existing label pill
        attempts = 0
        while any(_rects_overlap(pill_rect, existing) for existing in placed_pills) and attempts < 6:
            py1 = py1 + pill_h + 3 if py1 + 2 * pill_h + 5 < img_h else max(2, py1 - pill_h - 3)
            pill_rect = (px1, py1, px1 + pill_w, py1 + pill_h)
            attempts += 1

        placed_pills.append(pill_rect)
        draw.rounded_rectangle(
            pill_rect,
            radius=max(4, pad_y + 1),
            fill=style.rgb,
        )
        draw.text(
            (pill_rect[0] + pad_x, pill_rect[1] + pad_y - text_bbox[1]),
            text,
            fill=(255, 255, 255),
            font=font,
        )

    return composed


def count_grounded_fields(extraction: ReceiptExtraction | None) -> int:
    """Count how many primary fields have both a non-null value and a valid bounding box."""
    if extraction is None:
        return 0
    return sum(
        1 for f in extraction.grounded_fields().values() if f.value and f.bbox_2d is not None
    )


def get_field_legend(extraction: ReceiptExtraction | None = None) -> list[dict[str, str]]:
    """Return legend items for UI display (filtered to active fields if extraction provided)."""
    items = []
    active_keys = (
        {k for k, f in extraction.grounded_fields().items() if f.value and f.bbox_2d is not None}
        if extraction is not None
        else set(FIELD_STYLES.keys())
    )
    for key, style in FIELD_STYLES.items():
        if key in active_keys:
            items.append({"key": key, "label": style.label, "color": style.hex_color})
    return items
