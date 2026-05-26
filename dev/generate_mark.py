import openpyxl
import os

INPUT = r"D:\workspace\github\phone_scan\dev\test_data\out.txt"
OUTPUT = os.path.join(os.path.dirname(__file__), "mark.xlsx")

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "marks"
ws.append(["id", "url"])

with open(INPUT, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        url = parts[0]
        uid = url.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        ws.append([uid, url])

wb.save(OUTPUT)
print(f"Saved {OUTPUT}")