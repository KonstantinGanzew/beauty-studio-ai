"""Describe source links and class labels without treating spreadsheet pictures as masks."""
from collections import Counter
from io import BytesIO
import json
import re
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image, ImageDraw

from beautystudio.model_store import ROOT, digest

WORKBOOK = ROOT / "data/local/heal-zenodo-workbook-audit-v1/Facial Images.xlsx"
OUTPUT = ROOT / ".artifacts/heal-data-followup-v1"
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def main():
    original = json.loads((ROOT / "data/examples/heal-workbook-inspection-v1.json").read_text(encoding="utf-8"))
    if digest(WORKBOOK) != original["workbook_sha256"]:
        raise ValueError("Inspected workbook changed.")
    with zipfile.ZipFile(WORKBOOK) as archive:
        shared = ["".join(node.itertext()) for node in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("s:si", NS)]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        labels, source_cells = Counter(), []
        for row in sheet.findall("s:sheetData/s:row", NS)[1:]:
            for cell in row.findall("s:c", NS):
                value = cell.find("s:v", NS)
                if value is None or value.text is None:
                    continue
                text = shared[int(value.text)] if cell.attrib.get("t") == "s" else value.text
                column = re.sub(r"\d+$", "", cell.attrib["r"])
                if column == "C":
                    labels[text] += 1
                elif column == "A":
                    source_cells.append({"cell": cell.attrib["r"], "text": text})
        links = []
        for name in archive.namelist():
            if name.endswith(".rels"):
                links.extend(node.attrib["Target"] for node in ET.fromstring(archive.read(name)) if node.attrib.get("TargetMode") == "External")
        media = [row["part"] for row in original["embedded_images"]]
        canvas = Image.new("RGB", (8 * 150, ((len(media) + 7) // 8) * 170), "#20252b")
        draw = ImageDraw.Draw(canvas)
        for index, name in enumerate(media):
            with Image.open(BytesIO(archive.read(name))) as image:
                preview = image.convert("RGB")
                preview.thumbnail((146, 144), Image.Resampling.LANCZOS)
                x, y = index % 8 * 150, index // 8 * 170
                canvas.paste(preview, (x, y + 24))
                draw.text((x + 2, y + 4), name.rsplit("/", 1)[-1], fill="white")
        contact = OUTPUT / "workbook-contact.png"
        if contact.exists():
            raise ValueError("Review already exists.")
        canvas.save(contact)
    result = {"completed": True, "workbook_sha256": digest(WORKBOOK), "source_cells": source_cells,
              "author_provided_label_counts": dict(labels), "external_source_links": links,
              "image_count": len(media), "contact_sheet_sha256": digest(contact),
              "coordinates_or_pixel_masks_in_sheet_columns": False, "training_data_admitted": False,
              "code_sha256": digest(ROOT / "scripts/review_heal_workbook_sources.py")}
    with (ROOT / "data/examples/heal-workbook-provenance-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"completed": True, "source_cells": source_cells, "label_counts": dict(labels),
                      "external_source_links": links, "images": len(media)}), flush=True)


if __name__ == "__main__":
    main()
