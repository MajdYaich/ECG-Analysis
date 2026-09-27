"""Generate the portfolio figures from the consolidated CSV tables.

The script intentionally depends only on Pillow and the Python standard library,
so figures can be rebuilt without installing the training stack.
"""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#12355B"
BLUE = "#2B7BBB"
TEAL = "#18A999"
RED = "#D1495B"
GREY = "#68737D"
LIGHT = "#E8EEF3"
TEXT = "#17202A"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = ["arialbd.ttf", "segoeuib.ttf"] if bold else ["arial.ttf", "segoeui.ttf"]
    for name in names:
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


TITLE = font(34, True)
LABEL = font(23)
LABEL_BOLD = font(23, True)
SMALL = font(19)


def rows(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def base(title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (1400, 760), "white")
    draw = ImageDraw.Draw(image)
    draw.text((70, 40), title, font=TITLE, fill=NAVY)
    draw.line((70, 100, 1330, 100), fill=LIGHT, width=3)
    return image, draw


def axes(draw: ImageDraw.ImageDraw, left=180, top=140, right=1320, bottom=660) -> None:
    draw.line((left, top, left, bottom), fill=GREY, width=2)
    draw.line((left, bottom, right, bottom), fill=GREY, width=2)


def save(image: Image.Image, name: str) -> None:
    image.save(OUT / name, optimize=True)


def benchmark() -> None:
    data = sorted(rows("benchmark_models.csv"), key=lambda row: float(row["macro_f1"]))
    image, draw = base("Corrected exploratory benchmark")
    left, top, right, bottom = 330, 150, 1280, 650
    axes(draw, left, top, right, bottom)
    minimum, maximum = 0.60, 0.75
    for tick in [0.60, 0.65, 0.70, 0.75]:
        x = left + (tick - minimum) / (maximum - minimum) * (right - left)
        draw.line((x, top, x, bottom), fill=LIGHT, width=2)
        draw.text((x - 24, bottom + 16), f"{tick:.2f}", font=SMALL, fill=TEXT)
    slot = (bottom - top) / len(data)
    for index, row in enumerate(data):
        value = float(row["macro_f1"])
        y = top + index * slot + 14
        height = slot - 25
        x = left + (value - minimum) / (maximum - minimum) * (right - left)
        color = NAVY if row["candidate"] == "RNN1D BiLSTM" else TEAL if row["candidate"] == "CNN1D" else BLUE
        draw.rounded_rectangle((left, y, x, y + height), radius=8, fill=color)
        label_width = draw.textbbox((0, 0), row["candidate"], font=LABEL)[2]
        draw.text((left - label_width - 20, y + 8), row["candidate"], font=LABEL, fill=TEXT)
        draw.text((x + 12, y + 8), f"{value:.3f}", font=LABEL_BOLD, fill=color)
    draw.text((735, 710), "Macro-F1", font=LABEL, fill=TEXT)
    save(image, "benchmark_macro_f1.png")


def ptb_protocols() -> None:
    data = rows("ptbxl_split_results.csv")
    image, draw = base("PTB-XL evaluation protocols")
    left, top, right, bottom = 150, 150, 1320, 650
    axes(draw, left, top, right, bottom)
    lower, upper = 0.65, 0.93
    for tick in [0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        y = bottom - (tick - lower) / (upper - lower) * (bottom - top)
        draw.line((left, y, right, y), fill=LIGHT, width=2)
        draw.text((75, y - 12), f"{tick:.2f}", font=SMALL, fill=TEXT)
    metrics = [("macro_f1", "Macro-F1"), ("macro_precision", "Precision"), ("macro_auroc", "AUROC"), ("macro_auprc", "AUPRC")]
    group = (right - left) / len(metrics)
    width = 88
    for index, (key, label) in enumerate(metrics):
        center = left + (index + 0.5) * group
        for series, row in enumerate(data):
            value = float(row[key])
            x0 = center - width - 8 if series == 0 else center + 8
            y = bottom - (value - lower) / (upper - lower) * (bottom - top)
            color = NAVY if series == 0 else TEAL
            draw.rounded_rectangle((x0, y, x0 + width, bottom), radius=6, fill=color)
            draw.text((x0 + 10, y - 30), f"{value:.3f}", font=SMALL, fill=color)
        label_width = draw.textbbox((0, 0), label, font=LABEL)[2]
        draw.text((center - label_width / 2, bottom + 18), label, font=LABEL, fill=TEXT)
    draw.rounded_rectangle((830, 120, 855, 145), radius=4, fill=NAVY)
    draw.text((868, 118), "Official inter-patient", font=SMALL, fill=TEXT)
    draw.rounded_rectangle((1110, 120, 1135, 145), radius=4, fill=TEAL)
    draw.text((1148, 118), "Record-wise OOF", font=SMALL, fill=TEXT)
    save(image, "ptbxl_protocol_comparison.png")


def line_chart(title: str, labels: list[str], series: list[tuple[str, list[float], str]], y_min: float, y_max: float, ylabel: str, filename: str) -> None:
    image, draw = base(title)
    left, top, right, bottom = 150, 160, 1320, 640
    axes(draw, left, top, right, bottom)
    for step in range(6):
        value = y_min + step * (y_max - y_min) / 5
        y = bottom - (value - y_min) / (y_max - y_min) * (bottom - top)
        draw.line((left, y, right, y), fill=LIGHT, width=2)
        draw.text((74, y - 11), f"{value:.0f}", font=SMALL, fill=TEXT)
    points_x = [left + i * (right - left) / (len(labels) - 1) for i in range(len(labels))]
    for index, label in enumerate(labels):
        width = draw.textbbox((0, 0), label, font=SMALL)[2]
        draw.text((points_x[index] - width / 2, bottom + 18), label, font=SMALL, fill=TEXT)
    for _, values, color in series:
        points = [(x, bottom - (value - y_min) / (y_max - y_min) * (bottom - top)) for x, value in zip(points_x, values)]
        draw.line(points, fill=color, width=5, joint="curve")
        for x, y in points:
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="white", outline=color, width=4)
    legend_x = 660 if len(series) == 3 else 810
    spacing = 240 if len(series) == 3 else 280
    for index, (name, _, color) in enumerate(series):
        y = 120
        x = legend_x + index * spacing
        draw.line((x, y + 10, x + 38, y + 10), fill=color, width=5)
        draw.text((x + 48, y - 2), name, font=SMALL, fill=TEXT)
    draw.text((24, 360), ylabel, font=LABEL, fill=TEXT)
    save(image, filename)


def mit_gap() -> None:
    data = rows("mitbih_split_results.csv")
    line_chart(
        "MIT-BIH: split protocol changes apparent performance",
        [row["experiment"] for row in data],
        [
            ("Intra-patient", [float(row["macro_f1_intra_pct"]) for row in data], TEAL),
            ("Inter-patient", [float(row["macro_f1_inter_pct"]) for row in data], RED),
        ],
        35, 100, "Macro-F1 (%)", "mitbih_protocol_gap.png",
    )


def quant_storage() -> None:
    data = rows("quantization_storage.csv")
    image, draw = base("Post-training quantization reduces storage")
    left, top, right, bottom = 150, 150, 1320, 650
    axes(draw, left, top, right, bottom)
    maximum = 800
    for tick in [0, 200, 400, 600, 800]:
        y = bottom - tick / maximum * (bottom - top)
        draw.line((left, y, right, y), fill=LIGHT, width=2)
        draw.text((84, y - 11), str(tick), font=SMALL, fill=TEXT)
    group = (right - left) / len(data)
    width = 80
    for index, row in enumerate(data):
        center = left + (index + 0.5) * group
        for series, key in enumerate(["ptb_kib", "mit_kib"]):
            value = float(row[key])
            x0 = center - width - 7 if series == 0 else center + 7
            y = bottom - value / maximum * (bottom - top)
            draw.rounded_rectangle((x0, y, x0 + width, bottom), radius=6, fill=NAVY if series == 0 else TEAL)
        label = row["format"]
        box = draw.textbbox((0, 0), label, font=SMALL)
        draw.text((center - (box[2] - box[0]) / 2, bottom + 18), label, font=SMALL, fill=TEXT)
    draw.text((22, 360), "TFLite size (KiB)", font=LABEL, fill=TEXT)
    draw.rounded_rectangle((920, 118, 945, 143), radius=4, fill=NAVY)
    draw.text((958, 116), "PTB-XL", font=SMALL, fill=TEXT)
    draw.rounded_rectangle((1080, 118, 1105, 143), radius=4, fill=TEAL)
    draw.text((1118, 116), "MIT-BIH", font=SMALL, fill=TEXT)
    save(image, "quantization_storage.png")


def quant_accuracy() -> None:
    data = rows("quantization_pooled_macro_f1.csv")
    line_chart(
        "Accuracy retention across TFLite variants",
        [row["format"] for row in data],
        [
            ("PTB record-wise", [float(row["ptb_record_pct"]) for row in data], NAVY),
            ("PTB inter-patient", [float(row["ptb_inter_pct"]) for row in data], BLUE),
            ("MIT intra-patient", [float(row["mit_intra_pct"]) for row in data], TEAL),
        ],
        65, 96, "Macro-F1 (%)", "quantization_macro_f1.png",
    )


if __name__ == "__main__":
    benchmark()
    ptb_protocols()
    mit_gap()
    quant_storage()
    quant_accuracy()
    print(f"Generated five figures in {OUT}")
