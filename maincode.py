import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ──────────────────────────────────────────────
#  Настройки
# ──────────────────────────────────────────────
MODEL_PATH         = "pose_landmarker_lite.task"
OVERLAY_IMAGE_PATH = "maxresdefault.jpg"
OVERLAY_WINDOW_W   = 400
OVERLAY_WINDOW_H   = 400
FRAME_THRESHOLD    = 8
MIN_DETECTION_CONF = 0.5   # понижено для надёжности
MIN_TRACKING_CONF  = 0.5

Y_MARGIN   = 0.12
X_MARGIN   = 0.08
ELBOW_MIN  = 20
ELBOW_MAX  = 140

# Индексы ключевых точек MediaPipe Pose
NOSE            = 0
LEFT_EYE        = 2
RIGHT_EYE       = 5
LEFT_SHOULDER   = 11
LEFT_ELBOW      = 13
LEFT_WRIST      = 15
RIGHT_SHOULDER  = 12
RIGHT_ELBOW     = 14
RIGHT_WRIST     = 16
LEFT_INDEX_TIP  = 19   # кончик указательного пальца (левой)
RIGHT_INDEX_TIP = 20   # кончик указательного пальца (правой)

# ──────────────────────────────────────────────
#  Инициализация
# ──────────────────────────────────────────────
def create_landmarker():
    base_opts = python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = vision.PoseLandmarkerOptions(
        base_options=base_opts,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=MIN_DETECTION_CONF,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=MIN_TRACKING_CONF,
    )
    return vision.PoseLandmarker.create_from_options(opts)


def load_overlay(path: str):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[ВНИМАНИЕ] '{path}' не найден.")
    return img


# ──────────────────────────────────────────────
#  Вспомогательные функции
# ──────────────────────────────────────────────
def coords(lm):
    return [lm.x, lm.y, lm.z]


def angle_between(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    rad = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
          np.arctan2(a[1] - b[1], a[0] - b[0])
    deg = abs(rad * 180.0 / np.pi)
    return deg if deg <= 180.0 else 360.0 - deg


# ──────────────────────────────────────────────
#  Проверка позы — возвращает детальную информацию
# ──────────────────────────────────────────────
def check_pose(landmarks):
    """
    Эталонная поза: руки в стороны, ладони разведены.
    Все проверки строгие (AND), но с мягкими допусками.
    """
    nose = coords(landmarks[NOSE])
    leye = coords(landmarks[LEFT_EYE])
    reye = coords(landmarks[RIGHT_EYE])
    ls   = coords(landmarks[LEFT_SHOULDER])
    le   = coords(landmarks[LEFT_ELBOW])
    lw   = coords(landmarks[LEFT_WRIST])
    rs   = coords(landmarks[RIGHT_SHOULDER])
    re   = coords(landmarks[RIGHT_ELBOW])
    rw   = coords(landmarks[RIGHT_WRIST])
    lit  = coords(landmarks[LEFT_INDEX_TIP])
    rit  = coords(landmarks[RIGHT_INDEX_TIP])

    # ── Вертикаль ──────────────────────────────────
    # Нос выше плеч (хотя бы немного)
    nose_above = nose[1] < ls[1] - Y_MARGIN * 0.5 and nose[1] < rs[1] - Y_MARGIN * 0.5

    # Плечи примерно на одном уровне
    shoulders_level = abs(ls[1] - rs[1]) < Y_MARGIN * 3

    # Ладони на уровне плеч или чуть ниже (большой допуск)
    lw_y_ok = lw[1] > ls[1] - Y_MARGIN * 2 and lw[1] < ls[1] + Y_MARGIN * 5
    rw_y_ok = rw[1] > rs[1] - Y_MARGIN * 2 and rw[1] < rs[1] + Y_MARGIN * 5

    # Кончики пальцев выше ладоней
    fingers_up = lit[1] < lw[1] and rit[1] < rw[1]

    vertical_ok = nose_above and shoulders_level and lw_y_ok and rw_y_ok and fingers_up

    # ── Горизонталь ───────────────────────────────
    # Ладони разведены — каждая дальше от центра, чем её локоть
    nose_x = nose[0]
    lw_spread = abs(lw[0] - nose_x) > abs(le[0] - nose_x) + X_MARGIN * 0.5
    rw_spread = abs(rw[0] - nose_x) > abs(re[0] - nose_x) + X_MARGIN * 0.5

    # Ладони не слишком далеко друг от друга
    hands_dist = abs(rw[0] - lw[0])
    shoulder_width = abs(rs[0] - ls[0])
    hands_dist_ok = shoulder_width < hands_dist < shoulder_width * 5

    horizontal_ok = lw_spread and rw_spread and hands_dist_ok

    # ── Углы в локтях ─────────────────────────────
    l_angle = angle_between(ls, le, lw)
    r_angle = angle_between(rs, re, rw)
    l_angle_ok = ELBOW_MIN < l_angle < ELBOW_MAX
    r_angle_ok = ELBOW_MIN < r_angle < ELBOW_MAX
    angles_ok = l_angle_ok and r_angle_ok

    # ── Итог ──────────────────────────────────────
    matched = vertical_ok and horizontal_ok and angles_ok

    debug = {
        "vertical":     vertical_ok,
        "horizontal":   horizontal_ok,
        "angles":       angles_ok,
        "nose_above":   nose_above,
        "shldr_level":  shoulders_level,
        "lw_y_ok":      lw_y_ok,
        "rw_y_ok":      rw_y_ok,
        "fingers_up":   fingers_up,
        "lw_spread":    lw_spread,
        "rw_spread":    rw_spread,
        "hands_dist":   hands_dist_ok,
        "l_angle_ok":   l_angle_ok,
        "r_angle_ok":   r_angle_ok,
        "l_angle":      l_angle,
        "r_angle":      r_angle,
        "lw_x":         lw[0], "rw_x": rw[0],
        "lw_y":         lw[1], "rw_y": rw[1],
    }

    return matched, debug


# ──────────────────────────────────────────────
#  Главный цикл
# ──────────────────────────────────────────────
def main():
    overlay_img = load_overlay(OVERLAY_IMAGE_PATH)
    landmarker = create_landmarker()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ОШИБКА] Не удалось открыть камеру.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    counter = 0
    overlay_shown = False
    ts_ms = 0   # свой счётчик времени вместо CAP_PROP_POS_MSEC

    print("Камера запущена. Примите позу (руки в стороны, ладони шире локтей, пальцы вверх).")
    print("ESC — выход.\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        ts_ms += 33  # ~30 fps

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        result = landmarker.detect_for_video(mp_image, ts_ms)

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]

            # Рисуем точки и линии скелета
            for idx, lm in enumerate(landmarks):
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

            # Линии рук
            pairs = [
                (LEFT_SHOULDER, LEFT_ELBOW), (LEFT_ELBOW, LEFT_WRIST),
                (RIGHT_SHOULDER, RIGHT_ELBOW), (RIGHT_ELBOW, RIGHT_WRIST),
                (LEFT_SHOULDER, RIGHT_SHOULDER),
            ]
            for a, b in pairs:
                ax, ay = int(landmarks[a].x * w), int(landmarks[a].y * h)
                bx, by = int(landmarks[b].x * w), int(landmarks[b].y * h)
                cv2.line(frame, (ax, ay), (bx, by), (0, 200, 255), 2)

            matched, dbg = check_pose(landmarks)

            # Отладочная информация на экране
            y_off = 30
            cv2.putText(frame,
                        f"Vert:{'OK' if dbg['vertical'] else '--'} "
                        f"Horz:{'OK' if dbg['horizontal'] else '--'} "
                        f"Ang:{'OK' if dbg['angles'] else '--'}",
                        (10, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            y_off += 22
            cv2.putText(frame,
                        f"Nose^:{'OK' if dbg['nose_above'] else '--'} "
                        f"ShLvl:{'OK' if dbg['shldr_level'] else '--'} "
                        f"FngUp:{'OK' if dbg['fingers_up'] else '--'} "
                        f"Ly:{'OK' if dbg['lw_y_ok'] else '--'} "
                        f"Ry:{'OK' if dbg['rw_y_ok'] else '--'}",
                        (10, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            y_off += 20
            cv2.putText(frame,
                        f"Lspr:{'OK' if dbg['lw_spread'] else '--'} "
                        f"Rspr:{'OK' if dbg['rw_spread'] else '--'} "
                        f"Dist:{'OK' if dbg['hands_dist'] else '--'} "
                        f"Lang:{'OK' if dbg['l_angle_ok'] else '--'} "
                        f"Rang:{'OK' if dbg['r_angle_ok'] else '--'}",
                        (10, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            y_off += 20
            cv2.putText(frame,
                        f"L:{dbg['l_angle']:.0f} R:{dbg['r_angle']:.0f}  "
                        f"wx:{dbg['lw_x']:.2f}/{dbg['rw_x']:.2f}  "
                        f"wy:{dbg['lw_y']:.2f}/{dbg['rw_y']:.2f}",
                        (10, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

            if matched:
                counter = min(counter + 1, FRAME_THRESHOLD)
            else:
                counter = 0
                if overlay_shown:
                    cv2.destroyWindow("Совпадение!")
                    overlay_shown = False

            cv2.putText(frame, f"Counter: {counter}/{FRAME_THRESHOLD}",
                        (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            if counter >= FRAME_THRESHOLD:
                cv2.putText(frame, "ПОЗА СОВПАЛА!", (w // 2 - 160, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                if overlay_img is not None and not overlay_shown:
                    resized = cv2.resize(overlay_img, (OVERLAY_WINDOW_W, OVERLAY_WINDOW_H),
                                         interpolation=cv2.INTER_AREA)
                    cv2.imshow("Совпадение!", resized)
                    overlay_shown = True
        else:
            counter = 0
            cv2.putText(frame, "Поза не обнаружена — встаньте в камеру",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if overlay_shown:
                cv2.destroyWindow("Совпадение!")
                overlay_shown = False

        cv2.imshow("Pose Matcher", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print("Завершено.")


if __name__ == "__main__":
    main()
