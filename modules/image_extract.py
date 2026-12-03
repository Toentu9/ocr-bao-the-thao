"""Tách các hình ảnh minh họa (ảnh chụp, ảnh sự kiện...) ra khỏi ảnh bài báo đầu vào."""
import cv2
import numpy as np

_WORK_WIDTH = 900


def _find_photo_boxes(gray: np.ndarray, bgr_small: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Tìm các khối chữ nhật 'đặc' (ảnh) trên nền giấy sáng; chữ in chỉ phủ mật độ mực thấp nên bị loại."""
    h, w = gray.shape[:2]
    if h < 50 or w < 50:
        return []

    # Vùng đen phẳng nối với mép ảnh (góc trống sau khi xoay/kéo phẳng, mặt bàn tối) không phải ảnh minh họa
    dark_flat = (gray < 35).astype(np.uint8)
    n_lbl, lbl_map = cv2.connectedComponents(dark_flat, connectivity=4)
    border_lbls = set(np.unique(np.concatenate([lbl_map[0], lbl_map[-1], lbl_map[:, 0], lbl_map[:, -1]]))) - {0}
    exterior = np.isin(lbl_map, list(border_lbls)) if border_lbls else np.zeros_like(dark_flat, dtype=bool)
    exterior = cv2.dilate(exterior.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

    valid = gray[~exterior]
    if valid.size < 1000:
        return []

    # Độ sáng giấy ước lượng bằng phân vị cao; nền quá tối (dark mode) thì không áp dụng được
    paper_val = float(np.percentile(valid, 85))
    if paper_val < 110.0:
        return []

    # Phép đóng hình thái học xóa nét chữ mảnh (chữ đen trên giấy) nhưng giữ nguyên khối ảnh tối lớn
    k = max(15, (min(h, w) // 30) | 1)
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    closed = cv2.blur(closed, (k // 2 | 1, k // 2 | 1))
    mask = ((closed < paper_val * 0.66) & ~exterior).astype(np.uint8) * 255

    open_k = max(5, (k // 2) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (open_k, open_k)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < w * 0.25 or bh < h * 0.10 or bw * bh < w * h * 0.06:
            continue
        # Khối ảnh phải lấp đầy phần lớn khung chữ nhật bao quanh (trang xoay có thể làm góc bị cắt chéo)
        fill = float(cv2.contourArea(c)) / float(bw * bh)
        if fill < 0.5:
            continue
        # Bỏ khung gần như bao trọn cả trang (nền xám, viền bóng đổ...)
        if bw * bh > w * h * 0.85:
            continue
        # Nội dung bên trong phải thay đổi (ảnh thật), không phải mảng màu phẳng
        roi = gray[y:y + bh, x:x + bw]
        if float(roi.std()) < 18.0:
            continue
        # Ảnh thật phải tối hơn giấy rõ rệt (ảnh in đen trắng) hoặc có màu sắc (ảnh màu trên web)
        sat = float(cv2.cvtColor(bgr_small[y:y + bh, x:x + bw], cv2.COLOR_BGR2HSV)[:, :, 1].mean())
        if float(roi.mean()) > paper_val * 0.78 and sat < 45.0:
            continue
        boxes.append((x, y, bw, bh))

    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes


def extract_article_images(img_bgr: np.ndarray, max_images: int = 4) -> list[np.ndarray]:
    """
    Trả về danh sách ảnh minh họa (BGR, độ phân giải gốc) cắt từ ảnh bài báo, lớn nhất trước.
    Không tìm thấy ảnh nào thì trả về danh sách rỗng.
    """
    if img_bgr is None or img_bgr.size == 0:
        return []

    h, w = img_bgr.shape[:2]
    scale = _WORK_WIDTH / float(w) if w > _WORK_WIDTH else 1.0
    small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale != 1.0 else img_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    crops = []
    for x, y, bw, bh in _find_photo_boxes(gray, small)[:max_images]:
        x0, y0 = max(0, int(x / scale)), max(0, int(y / scale))
        x1, y1 = min(w, int((x + bw) / scale)), min(h, int((y + bh) / scale))
        crop = img_bgr[y0:y1, x0:x1]
        if crop.size:
            crops.append(crop)
    return crops


def encode_png(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    return buf.tobytes() if ok else b""
