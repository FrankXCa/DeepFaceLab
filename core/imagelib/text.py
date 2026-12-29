import cv2
import numpy as np


def get_text_image(shape, text, color=(1, 1, 1), border=0.2, font=None):
    """Render the ASCII overlay labels without depending on installed fonts."""
    h, w, c = shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    if text and h > 2 and w > 4:
        face = cv2.FONT_HERSHEY_SIMPLEX
        (width, height), baseline = cv2.getTextSize(text, face, 1, 1)
        scale = min((w - 4) / width, (h - 2) / (height + baseline))
        (_, height), baseline = cv2.getTextSize(text, face, scale, 1)
        origin = (2, (h + height - baseline) // 2)
        ink = tuple(int(channel * 255) for channel in color[:3])
        cv2.putText(canvas, text, origin, face, scale, ink, 1, cv2.LINE_AA)

    result = canvas / 255
    if c > 3:
        return np.concatenate((result, np.ones((h, w, c - 3))), axis=-1)
    return result[..., :c]


def draw_text( image, rect, text, color=(1,1,1), border=0.2, font=None):
    h,w,c = image.shape

    l,t,r,b = rect
    l = np.clip (l, 0, w-1)
    r = np.clip (r, 0, w-1)
    t = np.clip (t, 0, h-1)
    b = np.clip (b, 0, h-1)

    image[t:b, l:r] += get_text_image (  (b-t,r-l,c) , text, color, border, font )


def draw_text_lines (image, rect, text_lines, color=(1,1,1), border=0.2, font=None):
    text_lines_len = len(text_lines)
    if text_lines_len == 0:
        return

    l,t,r,b = rect
    h = b-t
    h_per_line = h // text_lines_len

    for i in range(0, text_lines_len):
        draw_text (image, (l, i*h_per_line, r, (i+1)*h_per_line), text_lines[i], color, border, font)

def get_draw_text_lines ( image, rect, text_lines, color=(1,1,1), border=0.2, font=None):
    image = np.zeros(image.shape, dtype=float)
    draw_text_lines ( image, rect, text_lines, color, border, font)
    return image
