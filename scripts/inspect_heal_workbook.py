"""Inspect an openly licensed XLSX as ZIP/XML; never run Excel or follow links."""
from collections import Counter
import hashlib
from io import BytesIO
import json
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

from beautystudio.model_store import ROOT, digest

OUTPUT = ROOT / "data/local/heal-zenodo-workbook-audit-v1"
METADATA = ROOT / ".artifacts/heal-data-followup-v1/zenodo-19845729.json"
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def main():
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    if metadata["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("Unexpected declared source license.")
    entry, = metadata["files"]
    if entry["key"] != "Facial Images.xlsx" or entry["size"] != 25636220:
        raise ValueError("Unexpected archive inventory.")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    path = OUTPUT / "Facial Images.xlsx"
    url = entry["links"]["self"]
    if urlparse(url).hostname != "zenodo.org" or urlparse(url).scheme != "https":
        raise ValueError("Expected the publisher's HTTPS file endpoint.")
    with urlopen(Request(url, headers={"User-Agent": "BeautyStudioAI-data-audit"}), timeout=40) as response:
        payload = response.read(entry["size"] + 1)
    if len(payload) != entry["size"] or "md5:" + hashlib.md5(payload).hexdigest() != entry["checksum"]:
        raise ValueError("Archive differs from publisher metadata.")
    with path.open("xb") as stream:
        stream.write(payload)
    sheets, images, external_domains, formulas = [], [], Counter(), 0
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        members = archive.infolist()
        if len(members) > 30000 or sum(item.file_size for item in members) > 500_000_000 or any(item.file_size > 60_000_000 for item in members):
            raise ValueError("Workbook exceeds bounded inspection limits.")
        names = archive.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            shared = ["".join(node.itertext()) for node in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("s:si", NS)]
        book = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet_names = [node.attrib["name"] for node in book.findall("s:sheets/s:sheet", NS)]
        for name in sorted(p for p in names if p.startswith("xl/worksheets/sheet") and p.endswith(".xml")):
            tree = ET.fromstring(archive.read(name))
            rows = tree.findall("s:sheetData/s:row", NS)
            headers = []
            if rows:
                for cell in rows[0].findall("s:c", NS):
                    value = cell.find("s:v", NS)
                    if value is not None and value.text:
                        text = shared[int(value.text)] if cell.attrib.get("t") == "s" else value.text
                        headers.append({"cell": cell.attrib.get("r"), "text": text[:120]})
                    else:
                        inline = cell.find("s:is", NS)
                        if inline is not None:
                            headers.append({"cell": cell.attrib.get("r"), "text": "".join(inline.itertext())[:120]})
            count = len(tree.findall(".//s:f", NS))
            formulas += count
            sheets.append({"part": name, "rows": len(rows), "first_row": headers, "formula_count": count})
        for name in names:
            if name.endswith(".rels"):
                for node in ET.fromstring(archive.read(name)):
                    if node.attrib.get("TargetMode") == "External":
                        external_domains[urlparse(node.attrib.get("Target", "")).netloc] += 1
            if name.startswith("xl/media/"):
                with Image.open(BytesIO(archive.read(name))) as image:
                    images.append({"part": name, "width": image.width, "height": image.height, "format": image.format})
        suspicious = [name for name in names if "vba" in name.lower() or "externallinks" in name.lower()]
    result = {"completed": True, "metadata_sha256": digest(METADATA), "workbook_sha256": digest(path),
              "publisher_checksum": entry["checksum"], "declared_license": "CC BY 4.0",
              "sheet_names": sheet_names, "sheets": sheets, "embedded_images": images,
              "external_link_domains": dict(external_domains), "formula_count": formulas,
              "active_or_external_parts": suspicious, "spreadsheet_application_executed": False,
              "external_links_followed": False, "training_data_admitted": False,
              "code_sha256": digest(ROOT / "scripts/inspect_heal_workbook.py")}
    with (ROOT / "data/examples/heal-workbook-inspection-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"completed": True, "sheet_names": sheet_names, "sheets": sheets,
                      "embedded_images": len(images), "external_link_domains": dict(external_domains),
                      "active_or_external_parts": suspicious}), flush=True)


if __name__ == "__main__":
    main()
