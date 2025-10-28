import base64
import cv2
import numpy as np
from io import BytesIO
from PIL import Image
import svgwrite
from typing import Tuple, Dict, List
from api.schemas import Landmark


def decode_base64_image(b64: str) -> np.ndarray:
    return np.array(Image.open(BytesIO(base64.b64decode(b64))))


def calculate_rotation_angle(landmarks: List[List[Landmark]]) -> float:
    if len(landmarks[0]) < 374:
        return 0.0
    left_eye = np.array([landmarks[0][33].x, landmarks[0][33].y])
    right_eye = np.array([landmarks[0][263].x, landmarks[0][263].y])
    delta = right_eye - left_eye
    return np.degrees(np.arctan2(delta[1], delta[0]))


def get_rotation_matrix(shape, angle):
    h, w = shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    return M, (new_w, new_h)


def rotate_image(img, M, size):
    return cv2.warpAffine(
        img, M, size, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
    )


def rotate_contours(
    contours: Dict[int, List[List[float]]], M
) -> Dict[int, List[List[float]]]:
    rotated = {}
    for k, pts in contours.items():
        pts_arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
        rotated[k] = cv2.transform(pts_arr, M).reshape(-1, 2).tolist()
    return rotated


def extract_contours(seg: np.ndarray) -> Dict[int, List[List[float]]]:
    gray = cv2.cvtColor(seg, cv2.COLOR_RGB2GRAY) if len(seg.shape) == 3 else seg
    contours_dict = {}
    for region in np.unique(gray):
        if region == 0:
            continue
        mask = (gray == region).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            largest = max(cnts, key=cv2.contourArea)
            epsilon = 0.002 * cv2.arcLength(largest, True)
            contours_dict[int(region)] = (
                cv2.approxPolyDP(largest, epsilon, True).reshape(-1, 2).tolist()
            )
    return contours_dict


def create_svg(img: np.ndarray, contours: Dict[int, List[List[float]]]) -> str:
    h, w = img.shape[:2]
    dwg = svgwrite.Drawing(size=(w, h))
    buf = BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()
    dwg.add(dwg.image(href=f"data:image/png;base64,{img_b64}", size=(w, h)))
    colors = [
        "#FF6B6B",
        "#4ECDC4",
        "#45B7D1",
        "#96CEB4",
        "#FFEAA7",
        "#DFE6E9",
        "#74B9FF",
    ]
    for i, pts in sorted(contours.items()):
        if len(pts) < 3:
            continue
        color = colors[(i - 1) % len(colors)]
        dwg.add(
            dwg.polygon(
                points=pts, fill=color, fill_opacity=0.4, stroke=color, stroke_width=2
            )
        )
    return dwg.tostring()


def process_facial_regions(
    image_b64: str, seg_b64: str, landmarks: List[List[Landmark]]
) -> Tuple[str, Dict[int, List[List[float]]]]:
    img = decode_base64_image(image_b64)
    seg = decode_base64_image(seg_b64)
    contours = extract_contours(seg)
    """
    angle = calculate_rotation_angle(landmarks)
    if abs(angle) > 5:
        M, size = get_rotation_matrix(img.shape, angle)
        img = rotate_image(img, M, size)
        contours = rotate_contours(contours, M)"""
    svg_str = create_svg(img, contours)
    return base64.b64encode(svg_str.encode()).decode(), contours
