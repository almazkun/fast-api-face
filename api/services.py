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


def match_segmentation_to_image(img: np.ndarray, seg: np.ndarray) -> np.ndarray:
    if img.shape[:2] != seg.shape[:2]:
        return cv2.resize(seg, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return seg


def rotate_image(img, M, size):
    return cv2.warpAffine(
        img, M, size, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
    )


def rotate_landmarks(landmarks: List[List[Landmark]], M) -> List[List[Landmark]]:
    rotated_landmarks = []
    for face in landmarks:
        rotated_face = []
        for lm in face:
            pt = np.array([[lm.x, lm.y]], dtype=np.float32).reshape(1, 1, 2)
            rotated_pt = cv2.transform(pt, M).reshape(2)
            rotated_face.append(Landmark(x=float(rotated_pt[0]), y=float(rotated_pt[1])))
        rotated_landmarks.append(rotated_face)
    return rotated_landmarks


def create_polygon_mask(shape: Tuple[int, int], points: List[Tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    pts = np.array(points, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def extract_face_mask_from_segmentation(seg: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(seg, cv2.COLOR_RGB2GRAY) if len(seg.shape) == 3 else seg
    face_mask = np.zeros(gray.shape, dtype=np.uint8)
    for region in np.unique(gray):
        if region > 0:
            face_mask[gray == region] = 255
    return face_mask


def extract_forehead(working_mask: np.ndarray, landmarks: List[Landmark]) -> Tuple[np.ndarray, np.ndarray]:
    eyebrow_indices = list(range(21, 27)) + list(range(251, 257))
    eyebrow_points = [(landmarks[i].x, landmarks[i].y) for i in eyebrow_indices]
    min_y = min(p[1] for p in eyebrow_points)
    
    forehead_mask = working_mask.copy()
    forehead_mask[int(min_y):, :] = 0
    
    eyebrow_polygon = create_polygon_mask(working_mask.shape, eyebrow_points)
    forehead_mask = cv2.bitwise_and(forehead_mask, cv2.bitwise_not(eyebrow_polygon))
    
    working_mask = cv2.bitwise_and(working_mask, cv2.bitwise_not(forehead_mask))
    return forehead_mask, working_mask


def extract_under_eye(working_mask: np.ndarray, landmarks: List[Landmark], indices: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    points = [(landmarks[i].x, landmarks[i].y) for i in indices]
    polygon_mask = create_polygon_mask(working_mask.shape, points)
    region_mask = cv2.bitwise_and(polygon_mask, working_mask)
    working_mask = cv2.bitwise_and(working_mask, cv2.bitwise_not(region_mask))
    return region_mask, working_mask


def extract_nose(working_mask: np.ndarray, landmarks: List[Landmark]) -> Tuple[np.ndarray, np.ndarray]:
    nose_indices = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 11, 12, 13, 14, 15, 16, 17, 18]
    points = [(landmarks[i].x, landmarks[i].y) for i in nose_indices]
    polygon_mask = create_polygon_mask(working_mask.shape, points)
    nose_mask = cv2.bitwise_and(polygon_mask, working_mask)
    working_mask = cv2.bitwise_and(working_mask, cv2.bitwise_not(nose_mask))
    return nose_mask, working_mask


def extract_face_contour_polygon(landmarks: List[Landmark]) -> List[Tuple[float, float]]:
    contour_indices = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 
                       379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 
                       234, 127, 162, 21, 54, 103, 67, 109, 10]
    return [(landmarks[i].x, landmarks[i].y) for i in contour_indices]


def extract_lower_face(working_mask: np.ndarray, landmarks: List[Landmark]) -> np.ndarray:
    contour_points = extract_face_contour_polygon(landmarks)
    face_interior = create_polygon_mask(working_mask.shape, contour_points)
    return cv2.bitwise_and(face_interior, working_mask)


def extract_ears(seg: np.ndarray, landmarks: List[Landmark]) -> Tuple[np.ndarray, np.ndarray]:
    face_mask = extract_face_mask_from_segmentation(seg)
    contour_points = extract_face_contour_polygon(landmarks)
    face_interior = create_polygon_mask(face_mask.shape, contour_points)
    exterior = cv2.bitwise_and(face_mask, cv2.bitwise_not(face_interior))
    
    num_labels, labels = cv2.connectedComponents(exterior)
    left_ear_mask = np.zeros_like(exterior)
    right_ear_mask = np.zeros_like(exterior)
    
    if num_labels > 1:
        components = []
        for label in range(1, num_labels):
            component_mask = (labels == label).astype(np.uint8) * 255
            x_coords = np.where(component_mask > 0)[1]
            if len(x_coords) > 0:
                components.append((label, np.mean(x_coords)))
        
        components.sort(key=lambda x: x[1])
        
        if len(components) >= 1:
            left_ear_mask = (labels == components[0][0]).astype(np.uint8) * 255
        if len(components) >= 2:
            right_ear_mask = (labels == components[-1][0]).astype(np.uint8) * 255
    
    return left_ear_mask, right_ear_mask


def extract_regions_from_mask(region_mask: np.ndarray, region_id: int) -> List[List[float]]:
    contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    epsilon = 0.002 * cv2.arcLength(largest, True)
    return cv2.approxPolyDP(largest, epsilon, True).reshape(-1, 2).tolist()


def carve_facial_regions(seg: np.ndarray, landmarks: List[Landmark]) -> Dict[int, List[List[float]]]:
    working_mask = extract_face_mask_from_segmentation(seg)
    regions = {}
    
    forehead_mask, working_mask = extract_forehead(working_mask, landmarks)
    regions[1] = extract_regions_from_mask(forehead_mask, 1)
    
    left_under_eye_indices = [226, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110, 25]
    left_under_eye_mask, working_mask = extract_under_eye(working_mask, landmarks, left_under_eye_indices)
    regions[2] = extract_regions_from_mask(left_under_eye_mask, 2)
    
    right_under_eye_indices = [446, 467, 260, 259, 257, 258, 286, 414, 463, 341, 256, 252, 253, 254, 339, 255]
    right_under_eye_mask, working_mask = extract_under_eye(working_mask, landmarks, right_under_eye_indices)
    regions[3] = extract_regions_from_mask(right_under_eye_mask, 3)
    
    nose_mask, working_mask = extract_nose(working_mask, landmarks)
    regions[5] = extract_regions_from_mask(nose_mask, 5)
    
    lower_face_mask = extract_lower_face(working_mask, landmarks)
    regions[4] = extract_regions_from_mask(lower_face_mask, 4)
    
    left_ear_mask, right_ear_mask = extract_ears(seg, landmarks)
    regions[6] = extract_regions_from_mask(left_ear_mask, 6)
    regions[7] = extract_regions_from_mask(right_ear_mask, 7)
    
    return {k: v for k, v in regions.items() if v}


def create_svg(img: np.ndarray, seg: np.ndarray, contours: Dict[int, List[List[float]]], landmarks: List[Landmark]) -> str:
    h, w = img.shape[:2]
    dwg = svgwrite.Drawing(size=(w, h))
    buf = BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()
    dwg.add(dwg.image(href=f"data:image/png;base64,{img_b64}", size=(w, h)))
    
    seg_buf = BytesIO()
    Image.fromarray(seg).save(seg_buf, format="PNG")
    seg_b64 = base64.b64encode(seg_buf.getvalue()).decode()
    dwg.add(dwg.image(href=f"data:image/png;base64,{seg_b64}", size=(w, h), opacity=0.3))
    
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7", "#DFE6E9", "#74B9FF"]
    for i, pts in sorted(contours.items()):
        if len(pts) < 3:
            continue
        color = colors[(i - 1) % len(colors)]
        dwg.add(dwg.polygon(points=pts, fill=color, fill_opacity=0.4, stroke=color, stroke_width=2))
    for lm in landmarks:
        dwg.add(dwg.circle(center=(lm.x, lm.y), r=2, fill="#00FF00", fill_opacity=0.8))
    return dwg.tostring()


def process_facial_regions(
    image_b64: str, seg_b64: str, landmarks: List[List[Landmark]]
) -> Tuple[str, Dict[int, List[List[float]]]]:
    img = decode_base64_image(image_b64)
    seg = decode_base64_image(seg_b64)
    seg = match_segmentation_to_image(img, seg)
    
    angle = calculate_rotation_angle(landmarks)
    if abs(angle) > 5:
        M, size = get_rotation_matrix(img.shape, angle)
        img = rotate_image(img, M, size)
        seg = rotate_image(seg, M, size)
        landmarks = rotate_landmarks(landmarks, M)
    
    contours = carve_facial_regions(seg, landmarks[0])
    svg_str = create_svg(img, seg, contours, landmarks[0])
    return base64.b64encode(svg_str.encode()).decode(), contours