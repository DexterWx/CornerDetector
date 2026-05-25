"""数据清洗和验证工具。

clean: 从 out.txt 下载图片并转换标注坐标，输出到 data/raw/ 目录。
render: 单张图片角点可视化，用于验证数据正确性。

规则：
- out.txt 每行格式: URL x1 y1 x2 y2 x3 y3 x4 y4
- 坐标是基于图片宽度缩放到固定 width 后的值
- A3 (标注框宽>高): width=4000
- A4 (标注框高>宽): width=2400
- 反算: actual_coord = annotated_coord * (actual_image_width / target_width)
"""

import argparse
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np


def parse_line(line):
    parts = line.strip().split()
    url = parts[0]
    coords = [int(v) for v in parts[1:9]]
    corners = [(coords[i], coords[i + 1]) for i in range(0, 8, 2)]
    return url, corners


def determine_paper_type(corners):
    """标注框宽>高 → A3 (width=4000)，反之 → A4 (width=2400)。"""
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    bbox_w = max(xs) - min(xs)
    bbox_h = max(ys) - min(ys)
    if bbox_w > bbox_h:
        return "a3", 4000
    else:
        return "a4", 2400


def convert_coords(corners, actual_img_width, target_width):
    """将标注坐标转换为实际像素坐标。"""
    scale = actual_img_width / target_width
    return [(round(x * scale), round(y * scale)) for x, y in corners]


def download_image(url, save_path):
    try:
        urllib.request.urlretrieve(url, save_path)
        return True
    except Exception as e:
        print(f"  Download failed: {e}")
        return False


def load_image(image_input):
    """加载图片，支持本地路径和URL。"""
    if image_input.startswith("http"):
        tmp_path = "_tmp_render.jpg"
        urllib.request.urlretrieve(image_input, tmp_path)
        img = cv2.imread(tmp_path)
        Path(tmp_path).unlink(missing_ok=True)
        return img
    else:
        return cv2.imread(image_input)


def process_one(i, line, train_idx, output_dir, name_counter, total):
    url, corners = parse_line(line)
    subset = "train" if i in train_idx else "val"

    url_key = url.split("/")[-1].split(".")[0]
    if url_key in name_counter:
        name_counter[url_key] += 1
        fname = f"{url_key}_{name_counter[url_key]}"
    else:
        name_counter[url_key] = 0
        fname = url_key

    img_path = output_dir / subset / "images" / f"{fname}.jpg"
    label_path = output_dir / subset / "labels" / f"{fname}.txt"

    print(f"[{i+1}/{total}] {subset} {fname}")

    if img_path.exists():
        img = cv2.imread(str(img_path))
        if img is None:
            return False
        actual_w = img.shape[1]
    else:
        if not download_image(url, str(img_path)):
            return False
        img = cv2.imread(str(img_path))
        if img is None:
            print("  Image read failed, removing file")
            img_path.unlink(missing_ok=True)
            return False
        actual_w = img.shape[1]

    _, target_w = determine_paper_type(corners)
    actual_corners = convert_coords(corners, actual_w, target_w)

    label_str = ",".join(f"{x},{y}" for x, y in actual_corners)
    with open(label_path, "w", encoding="utf-8") as lf:
        lf.write(label_str + "\n")

    return True


def cmd_clean(args):
    random.seed(42)

    with open(args.input, "r", encoding="utf-8") as f:
        lines = [l for l in f if l.strip()]

    if args.limit > 0:
        lines = lines[:args.limit]

    indices = list(range(len(lines)))
    random.shuffle(indices)
    split_point = int(len(lines) * args.train_ratio)
    train_idx = set(indices[:split_point])

    for img_dir in ["train/images", "train/labels", "val/images", "val/labels"]:
        (args.output / img_dir).mkdir(parents=True, exist_ok=True)

    success = 0
    fail = 0
    name_counter = {}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process_one, i, line, train_idx, args.output, name_counter, len(lines)): i
            for i, line in enumerate(lines)
        }
        for future in as_completed(futures):
            if future.result():
                success += 1
            else:
                fail += 1

    print(f"\nDone: {success} success, {fail} failed, total {len(lines)}")


def cmd_render(args):
    img = load_image(args.image)
    if img is None:
        print(f"Cannot load image: {args.image}")
        return

    coords = [int(v) for v in args.coords]
    corners = [(coords[i], coords[i + 1]) for i in range(0, 8, 2)]

    # 绘制四边形和角点（直接使用输入坐标，不做转换）
    pts = np.array(corners, dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=3)
    for idx, (x, y) in enumerate(corners):
        cv2.circle(img, (x, y), 8, (0, 0, 255), -1)
        cv2.putText(img, str(idx + 1), (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    paper_type, _ = determine_paper_type(corners)
    info = f"{paper_type}"
    cv2.putText(img, info, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    if args.output:
        cv2.imwrite(args.output, img)
        print(f"Saved to {args.output}")
    else:
        cv2.imshow("render", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print(f"Paper: {paper_type}")
    print(f"Corners: {corners}")


def main():
    parser = argparse.ArgumentParser(description="数据清洗和验证工具")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # clean 组
    p_clean = subparsers.add_parser("clean", help="从 out.txt 洗数据到 raw 目录")
    p_clean.add_argument("--input", default=r"D:\workspace\github\phone_scan\dev\test_data\out.txt",
                         help="输入标注文件路径")
    p_clean.add_argument("--output", default=str(Path(__file__).resolve().parent / "raw"),
                         help="输出目录")
    p_clean.add_argument("--train_ratio", type=float, default=0.9,
                         help="训练集比例 (default: 0.9)")
    p_clean.add_argument("--workers", type=int, default=8,
                         help="下载线程数 (default: 8)")
    p_clean.add_argument("--limit", type=int, default=0,
                         help="处理数量上限，0=全部 (default: 0)")
    p_clean.set_defaults(func=cmd_clean)

    # render 组
    p_render = subparsers.add_parser("render", help="单张图片角点可视化验证")
    p_render.add_argument("--image", required=True,
                          help="图片路径或URL")
    p_render.add_argument("--coords", required=True, nargs=8, type=int,
                          help="标注坐标: x1 y1 x2 y2 x3 y3 x4 y4")
    p_render.add_argument("--output", default=None,
                          help="输出图片路径，不指定则弹窗显示")
    p_render.set_defaults(func=cmd_render)

    args = parser.parse_args()
    args.output = Path(args.output) if args.command == "clean" else args.output
    args.func(args)


if __name__ == "__main__":
    main()