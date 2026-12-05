import cv2
import numpy as np
from pathlib import Path


IMAGE_PATH = "/Users/yinggao/SurferDetection/glare/own_glare.jpg"

image = cv2.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError(
        f"Cannot open {IMAGE_PATH}. Check the filename and folder."
    )

# OpenCV 使用 BGR 图片；转成 HSV 后更容易按“亮度高、颜色不饱和”筛选
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
saturation = hsv[:, :, 1]
value = hsv[:, :, 2]

# 初始阈值：亮度高 (V > 220)，颜色饱和度低 (S < 70)
# 如果 mask 选得太少/太多，之后可以调这两个数
mask = np.where((value > 220) & (saturation < 70), 255, 0).astype(np.uint8)

# 只在海面附近检测，排除天空和前景沙滩
h, w = mask.shape
water_roi = np.zeros((h, w), dtype=np.uint8)

# 按这张照片的地平线位置先粗略设定，运行后可微调
water_roi[int(0.64 * h):int(0.76 * h), :] = 255

mask = cv2.bitwise_and(mask, water_roi)


# 清掉零散小点，并稍微扩展 glare 区域，覆盖边缘
kernel = np.ones((3, 3), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.dilate(mask, kernel, iterations=1)

# Telea 根据 mask 周围的像素填补被标出的区域
corrected = cv2.inpaint(image, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

# Save alongside the project outputs regardless of the current working directory.
output_dir = Path(__file__).resolve().parent.parent / "results"
output_dir.mkdir(exist_ok=True)

cv2.imwrite(str(output_dir / "glare_mask.png"), mask)
cv2.imwrite(str(output_dir / "glare_telea.jpg"), corrected)

# 做一张叠加图，方便检查 mask 选中了哪些位置
overlay = image.copy()
red = np.zeros_like(image)
red[:, :] = (0, 0, 255)  # BGR 红色
selected = mask > 0
overlay[selected] = (
    0.5 * image[selected] + 0.5 * red[selected]
).astype(np.uint8)
cv2.imwrite(str(output_dir / "glare_overlay.jpg"), overlay)

# Build a presentation-ready 2x2 figure. Each tile uses the same dimensions,
# with a compact title bar and a neutral margin around its image.
tile_w, tile_h = 900, 650
bar_h, margin = 54, 18
background = (248, 248, 246)
ink = (35, 39, 43)


def fit_image(source, width, height):
    """Resize an image to fit a box without changing its aspect ratio."""
    src_h, src_w = source.shape[:2]
    scale = min(width / src_w, height / src_h)
    resized = cv2.resize(
        source,
        (max(1, int(src_w * scale)), max(1, int(src_h * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    canvas = np.full((height, width, 3), background, dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def make_tile(title, content):
    tile = np.full((tile_h, tile_w, 3), background, dtype=np.uint8)
    cv2.putText(tile, title, (margin, 37), cv2.FONT_HERSHEY_SIMPLEX,
                0.78, ink, 2, cv2.LINE_AA)
    tile[bar_h:tile_h - margin, margin:tile_w - margin] = fit_image(
        content, tile_w - 2 * margin, tile_h - bar_h - margin
    )
    cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (215, 218, 220), 1)
    return tile


# This crop is centered on the two surfers near the middle-right of this image.
# Keep its coordinates explicit so the selected area is easy to review/change.
crop_x1, crop_y1, crop_x2, crop_y2 = 1040, 875, 1240, 1015
crop_x1, crop_x2 = max(0, crop_x1), min(image.shape[1], crop_x2)
crop_y1, crop_y2 = max(0, crop_y1), min(image.shape[0], crop_y2)
original_crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
inpainted_crop = corrected[crop_y1:crop_y2, crop_x1:crop_x2]

# Make the fourth tile a labeled side-by-side crop comparison.
compare_h = tile_h - bar_h - margin
compare = np.full((compare_h, tile_w - 2 * margin, 3), background, dtype=np.uint8)
half_w = compare.shape[1] // 2
label_h = 34
for x, label, crop in ((0, "Original", original_crop),
                       (half_w, "Telea inpainting", inpainted_crop)):
    cv2.putText(compare, label, (x + 10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, ink, 1, cv2.LINE_AA)
    fitted = fit_image(crop, half_w - 12, compare_h - label_h - 8)
    compare[label_h:label_h + fitted.shape[0],
            x + (half_w - fitted.shape[1]) // 2:
            x + (half_w - fitted.shape[1]) // 2 + fitted.shape[1]] = fitted
cv2.line(compare, (half_w, 0), (half_w, compare_h - 1), (200, 204, 207), 1)

tiles = [
    make_tile("1  Original", image),
    make_tile("2  Current glare mask (red overlay)", overlay),
    make_tile("3  Telea inpainting output", corrected),
    make_tile("4  Surfer crop comparison", compare),
]
gutter = 24
figure = np.full((2 * tile_h + 3 * gutter, 2 * tile_w + 3 * gutter, 3),
                 background, dtype=np.uint8)
for tile, (row, col) in zip(tiles, ((0, 0), (0, 1), (1, 0), (1, 1))):
    y = gutter + row * (tile_h + gutter)
    x = gutter + col * (tile_w + gutter)
    figure[y:y + tile_h, x:x + tile_w] = tile

figure_path = output_dir / "glare_comparison.png"
cv2.imwrite(str(figure_path), figure)
mask_percentage = 100.0 * np.count_nonzero(mask) / mask.size

print(f"Mask coverage: {mask_percentage:.2f}% of image pixels")
print("Saved:")
print(f"  {output_dir / 'glare_mask.png'}")
print(f"  {output_dir / 'glare_overlay.jpg'}")
print(f"  {output_dir / 'glare_telea.jpg'}")
print(f"  {figure_path}")
