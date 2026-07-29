import cv2
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# COMPUTER VISION IMAGE ENHANCEMENT & GEOMETRICAL TRANSFORMATIONS
# ============================================================

image_path = "images/imageinput.jpg"

img = cv2.imread(image_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# Helper Function
# ============================================================

def show_result(title, output):
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(output, cmap="gray" if len(output.shape) == 2 else None)
    plt.title(title)
    plt.axis("off")

    plt.show()


# ============================================================
# (A) SPATIAL DOMAIN ENHANCEMENT
# ============================================================

# 1. Brightness Adjustment

brightness = 50
bright = cv2.convertScaleAbs(img, alpha=1, beta=brightness)

show_result("Brightness Adjustment", bright)


# ============================================================

# 2. Contrast Adjustment

contrast = 1.7
contrast_img = cv2.convertScaleAbs(img, alpha=contrast, beta=0)

show_result("Contrast Adjustment", contrast_img)


# ============================================================

# 3. Image Negative

negative = 255 - img

show_result("Image Negative", negative)


# ============================================================

# 4. Log Transformation

c = 255 / np.log(1 + np.max(img))

log_img = c * np.log(1 + img.astype(np.float32))
log_img = np.array(log_img, dtype=np.uint8)

show_result("Log Transformation", log_img)


# ============================================================

# 5. Gamma Transformation

gamma = 2.2

gamma_img = np.array(
    255 * (img / 255) ** gamma,
    dtype="uint8"
)

show_result("Gamma Transformation", gamma_img)


# ============================================================

# 6. Thresholding

gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

threshold_value = 127

_, thresh = cv2.threshold(
    gray,
    threshold_value,
    255,
    cv2.THRESH_BINARY
)

show_result("Thresholding", thresh)


# ============================================================

# 7. Contrast Stretching

min_val = np.min(img)
max_val = np.max(img)

stretch = ((img - min_val) / (max_val - min_val)) * 255

stretch = np.uint8(stretch)

show_result("Contrast Stretching", stretch)


# ============================================================
# (B) GEOMETRICAL TRANSFORMATIONS
# ============================================================

rows, cols = img.shape[:2]


# ============================================================

# i. Translation

tx = 100
ty = 60

M = np.float32([
    [1, 0, tx],
    [0, 1, ty]
])

translated = cv2.warpAffine(
    img,
    M,
    (cols, rows)
)

show_result("Translation", translated)


# ============================================================

# ii. Scaling

scale_x = 1.5
scale_y = 1.5

scaled = cv2.resize(
    img,
    None,
    fx=scale_x,
    fy=scale_y
)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(scaled)
plt.title("Scaling")
plt.axis("off")

plt.show()


# ============================================================

# iii. Rotation

angle = 45

M = cv2.getRotationMatrix2D(
    (cols / 2, rows / 2),
    angle,
    1
)

rotated = cv2.warpAffine(
    img,
    M,
    (cols, rows)
)

show_result("Rotation", rotated)


# ============================================================

# iv. Horizontal Reflection

horizontal = cv2.flip(img, 1)

show_result("Horizontal Reflection", horizontal)


# ============================================================

# v. Vertical Reflection

vertical = cv2.flip(img, 0)

show_result("Vertical Reflection", vertical)


# ============================================================

# vi. Reflection About Origin

origin = cv2.flip(img, -1)

show_result("Reflection About Origin", origin)


# ============================================================

# vii. Shearing Along X-axis

shear_x = 0.4

M = np.float32([
    [1, shear_x, 0],
    [0, 1, 0]
])

shearX = cv2.warpAffine(
    img,
    M,
    (int(cols + rows * shear_x), rows)
)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(shearX)
plt.title("Shear X")
plt.axis("off")

plt.show()


# ============================================================

# viii. Shearing Along Y-axis

shear_y = 0.4

M = np.float32([
    [1, 0, 0],
    [shear_y, 1, 0]
])

shearY = cv2.warpAffine(
    img,
    M,
    (cols, int(rows + cols * shear_y))
)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(shearY)
plt.title("Shear Y")
plt.axis("off")

plt.show()


# ============================================================

# ix. Affine Transformation

pts1 = np.float32([
    [50, 50],
    [200, 50],
    [50, 200]
])

pts2 = np.float32([
    [10, 100],
    [200, 50],
    [100, 250]
])

M = cv2.getAffineTransform(pts1, pts2)

affine = cv2.warpAffine(
    img,
    M,
    (cols, rows)
)

show_result("Affine Transformation", affine)