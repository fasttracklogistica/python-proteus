import sys
import os
import threading
import time
import urllib.request
import pyrealsense2 as rs
import numpy as np
import cv2
from flask import Flask, Response, jsonify

app = Flask(__name__)

# --- CONFIGURACIÓN ---
MAX_DISTANCE_M = 2.2
MIN_DISTANCE_M = 0.25
AI_CONFIDENCE = 0.25
MODEL_PATH = "./yolov5n.onnx"
MODEL_URL = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx"

# Zona de trabajo (ROI) sobre la plataforma gris de la balanza
ROI_X1, ROI_Y1 = 98, 65
ROI_X2, ROI_Y2 = 432, 422

# Descargar automáticamente YOLOv5n ONNX (7.5 MB) desde GitHub oficial si no existe
if not os.path.exists(MODEL_PATH):
    print("[IA] Descargando modelo ligero YOLOv5n ONNX (7.5 MB) desde GitHub...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("[IA] Modelo descargado correctamente.")

print("[IA] Cargando red neuronal YOLOv5n en OpenCV DNN (CPU)...")
net = cv2.dnn.readNetFromONNX(MODEL_PATH)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
print("[IA] Red neuronal lista (0 MB extra, sin GPU).")

# Validar cámara Intel RealSense
ctx = rs.context()
connected_devices = ctx.query_devices()
if len(connected_devices) == 0:
    print("\n" + "=" * 65)
    print(" [ERROR CRÍTICO] No se detectó ninguna cámara Intel RealSense.")
    print("=" * 65)
    sys.exit(1)

dev_info = connected_devices[0]
print(f"[RealSense] Dispositivo: {dev_info.get_info(rs.camera_info.name)} (S/N: {dev_info.get_info(rs.camera_info.serial_number)})")

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

try:
    profile = pipeline.start(config)
except Exception as e:
    print(f"\n[ERROR] No se pudo inicializar los streams de RealSense: {e}")
    sys.exit(1)

align = rs.align(rs.stream.color)
depth_sensor = profile.get_device().first_depth_sensor()
try:
    if depth_sensor.supports(rs.option.visual_preset):
        depth_sensor.set_option(rs.option.visual_preset, 4)
except Exception:
    pass

spatial_filter = rs.spatial_filter()
temporal_filter = rs.temporal_filter()
hole_filling = rs.hole_filling_filter(1)

depth_scale = depth_sensor.get_depth_scale()
intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()

# Estado global
frame_lock = threading.Lock()
latest_color_image = None
latest_depth_image = None

last_measurement_lock = threading.Lock()
last_measurement = []
last_alert_message = ""
cached_base_depth_m = None


def pixel_to_3d(x, y, depth_m):
    """Convierte un píxel (x, y) con profundidad real a coordenadas métricas 3D (X, Y, Z)."""
    return np.array(rs.rs2_deproject_pixel_to_point(intrinsics, [float(x), float(y)], float(depth_m)))


def calibrar_base():
    """Guarda la distancia 3D de la balanza vacía para calcular el alto del paquete."""
    global cached_base_depth_m
    with frame_lock:
        if latest_depth_image is None:
            return False
        depth_image = latest_depth_image.copy()

    roi_depth = depth_image[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    valid_depths = roi_depth[(roi_depth > MIN_DISTANCE_M) & (roi_depth < MAX_DISTANCE_M)]
    if len(valid_depths) > 40:
        cached_base_depth_m = float(np.median(valid_depths))
        print(f"[CALIBRACIÓN 3D OK] Distancia base balanza: {cached_base_depth_m:.3f} m")
    else:
        cached_base_depth_m = None
        print("[AVISO CALIBRACIÓN] Pocos puntos 3D en la base; se usará el entorno inmediato de la caja.")
    return True


def camera_worker():
    """Hilo continuo de adquisición de frames desde RealSense."""
    global latest_color_image, latest_depth_image
    while True:
        try:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if depth_frame:
                depth_frame = spatial_filter.process(depth_frame)
                depth_frame = temporal_filter.process(depth_frame)
                depth_frame = hole_filling.process(depth_frame)

            if not depth_frame or not color_frame:
                continue

            color_img = np.asanyarray(color_frame.get_data())
            depth_img = np.asanyarray(depth_frame.get_data()) * depth_scale

            with frame_lock:
                latest_color_image = color_img
                latest_depth_image = depth_img
        except Exception:
            time.sleep(0.01)


def detectar_objetos_onnx(roi_bgr):
    """Ejecuta YOLOv5n ONNX (7.5 MB de GitHub) usando OpenCV DNN puro en CPU."""
    orig_h, orig_w = roi_bgr.shape[:2]
    img_resized = cv2.resize(roi_bgr, (640, 640))
    blob = cv2.dnn.blobFromImage(img_resized, 1 / 255.0, (640, 640), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward()

    # Salida YOLOv5: (1, 25200, 85) -> [cx, cy, w, h, obj_conf, 80_clases...]
    predictions = np.squeeze(outputs)
    obj_conf = predictions[:, 4]
    predictions = predictions[obj_conf > AI_CONFIDENCE]

    if len(predictions) == 0:
        return []

    class_scores = predictions[:, 5:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = predictions[:, 4] * np.max(class_scores, axis=1)

    keep = scores > AI_CONFIDENCE
    predictions = predictions[keep]
    class_ids = class_ids[keep]
    scores = scores[keep]

    boxes = []
    confidences = []
    scale_x = orig_w / 640.0
    scale_y = orig_h / 640.0

    for pred, score in zip(predictions, scores):
        cx, cy, w, h = pred[:4]
        x1 = int((cx - w / 2) * scale_x)
        y1 = int((cy - h / 2) * scale_y)
        bw = int(w * scale_x)
        bh = int(h * scale_y)
        boxes.append([x1, y1, bw, bh])
        confidences.append(float(score))

    indices = cv2.dnn.NMSBoxes(boxes, confidences, AI_CONFIDENCE, 0.45)
    detections = []
    if len(indices) > 0:
        for i in indices.flatten():
            detections.append({
                "box": boxes[i],
                "class_id": int(class_ids[i]),
                "score": confidences[i]
            })
    return detections


def medir_paquete_actual():
    """1) La IA (YOLOv5n) detecta el paquete en RGB sobre la balanza gris.
       2) El sensor 3D extrae Largo, Ancho y Alto reales en centímetros."""
    global last_measurement, last_alert_message
    with frame_lock:
        if latest_color_image is None or latest_depth_image is None:
            print("[AVISO] La cámara aún no ha capturado frames.")
            return
        color_image = latest_color_image.copy()
        depth_image = latest_depth_image.copy()

    roi_crop = color_image[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    detections = detectar_objetos_onnx(roi_crop)

    detected_items = []
    hand_detected = False

    for det in detections:
        # Clase 0 en COCO es 'person' (mano o brazo del operador)
        if det["class_id"] == 0:
            hand_detected = True
            continue

        x, y, bw, bh = det["box"]
        x1 = max(ROI_X1, ROI_X1 + x)
        y1 = max(ROI_Y1, ROI_Y1 + y)
        x2 = min(ROI_X2, ROI_X1 + x + bw)
        y2 = min(ROI_Y2, ROI_Y1 + y + bh)

        if (x2 - x1) < 15 or (y2 - y1) < 15:
            continue

        # Refinar el ángulo rotado exacto de la caja dentro del recuadro detectado por la IA
        sub_roi = roi_crop[max(0, y):min(roi_crop.shape[0], y + bh), max(0, x):min(roi_crop.shape[1], x + bw)]
        gray = cv2.cvtColor(sub_roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 110)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours and cv2.contourArea(max(contours, key=cv2.contourArea)) > 150:
            cnt = max(contours, key=cv2.contourArea)
            cnt_global = cnt + np.array([[[x1, y1]]])
            rect = cv2.minAreaRect(cnt_global)
            box_pts = np.int32(cv2.boxPoints(rect))
        else:
            box_pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)

        # Medición 3D dentro de la caja detectada
        obj_depths = depth_image[y1:y2, x1:x2]
        valid_obj = obj_depths[(obj_depths > MIN_DISTANCE_M) & (obj_depths < MAX_DISTANCE_M)]

        if len(valid_obj) > 10:
            top_distance_m = float(np.median(valid_obj))
        elif cached_base_depth_m is not None:
            top_distance_m = cached_base_depth_m - 0.05
        else:
            top_distance_m = 1.0

        # Calcular distancia de la base alrededor de la caja si no hay calibración previa
        if cached_base_depth_m is not None:
            base_m = cached_base_depth_m
        else:
            pad = 25
            bx1, by1 = max(ROI_X1, x1 - pad), max(ROI_Y1, y1 - pad)
            bx2, by2 = min(ROI_X2, x2 + pad), min(ROI_Y2, y2 + pad)
            outer_mask = np.zeros(depth_image.shape, dtype=np.uint8)
            outer_mask[by1:by2, bx1:bx2] = 255
            outer_mask[y1:y2, x1:x2] = 0
            ring_depths = depth_image[(outer_mask == 255) & (depth_image > MIN_DISTANCE_M) & (depth_image < MAX_DISTANCE_M)]
            base_m = float(np.median(ring_depths)) if len(ring_depths) > 20 else top_distance_m

        alto_cm = round(max(0.5, (base_m - top_distance_m) * 100.0), 1)

        pts_3d = [pixel_to_3d(pt[0], pt[1], top_distance_m) for pt in box_pts]
        side_1_cm = np.linalg.norm(pts_3d[0] - pts_3d[1]) * 100.0
        side_2_cm = np.linalg.norm(pts_3d[1] - pts_3d[2]) * 100.0

        largo_cm = round(max(side_1_cm, side_2_cm), 1)
        ancho_cm = round(min(side_1_cm, side_2_cm), 1)

        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        label = f"{largo_cm:.1f} x {ancho_cm:.1f} x {alto_cm:.1f} cm"

        detected_items.append({
            "box": box_pts,
            "label": label,
            "center": (cx, cy)
        })

        print(f"\n=======================================================")
        print(f"[IA YOLOv5n + 3D] Largo: {largo_cm:.1f} cm | Ancho: {ancho_cm:.1f} cm | Alto: {alto_cm:.1f} cm")
        print(f"=======================================================\n")

    alert_msg = ""
    if hand_detected:
        alert_msg = "ALERTA IA: Mano/Brazo detectado en la zona"
        print("\n[ALERTA IA] Mano o brazo detectado. Medicion bloqueada.\n")
    elif len(detected_items) > 1:
        alert_msg = f"ALERTA IA: {len(detected_items)} paquetes detectados juntos"
        print(f"\n[ALERTA IA] {len(detected_items)} objetos detectados al mismo tiempo.\n")
    elif not detected_items:
        print("\n[AVISO IA] No se detecto ningun paquete dentro del recuadro.\n")

    with last_measurement_lock:
        last_measurement = detected_items
        last_alert_message = alert_msg


def console_listener():
    time.sleep(1.5)
    calibrar_base()
    print("\n" + "=" * 55)
    print(" SISTEMA IA (YOLOv5n GITHUB 7.5MB) + 3D LISTO")
    print(" Presione [ENTER] para escanear.")
    print("=" * 55 + "\n")
    while True:
        try:
            sys.stdin.readline()
            medir_paquete_actual()
        except (EOFError, KeyboardInterrupt):
            break


def generate_frames():
    while True:
        with frame_lock:
            if latest_color_image is None:
                time.sleep(0.03)
                continue
            output = latest_color_image.copy()

        with last_measurement_lock:
            boxes_to_draw = list(last_measurement)
            alert_msg = last_alert_message

        cv2.rectangle(output, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), (0, 255, 255), 2)

        if alert_msg:
            cv2.rectangle(output, (15, 10), (625, 45), (0, 0, 200), -1)
            cv2.putText(output, alert_msg, (25, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        if boxes_to_draw:
            color_box = (0, 0, 255) if len(boxes_to_draw) > 1 else (0, 255, 0)
            for item in boxes_to_draw:
                cv2.drawContours(output, [item["box"]], 0, color_box, 3)
                cx, cy = item["center"]
                cv2.circle(output, (cx, cy), 4, (0, 0, 255), -1)
                cv2.rectangle(output, (max(5, cx - 115), max(5, cy - 22)), (cx + 120, cy + 5), (0, 0, 0), -1)
                cv2.putText(output, item["label"], (max(10, cx - 110), max(30, cy)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color_box, 2, cv2.LINE_AA)
        elif not alert_msg:
            cv2.putText(output, "Coloque la caja dentro del recuadro y presione [ENTER]", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        _, buffer = cv2.imencode('.jpg', output)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)


@app.route('/')
def index():
    return '''<html>
<body style="background:#111;color:#fff;font-family:sans-serif;text-align:center;">
    <h3>Intel RealSense - IA YOLOv5n (GitHub) + 3D</h3>
    <button onclick="fetch('/calibrate', {method:'POST'})" style="padding:10px 18px;font-size:15px;background:#007bff;color:#fff;border:none;border-radius:4px;cursor:pointer;margin-right:10px;margin-bottom:12px;">Calibrar Altura Base</button>
    <button onclick="fetch('/scan', {method:'POST'})" style="padding:10px 22px;font-size:15px;background:#28a745;color:#fff;border:none;border-radius:4px;cursor:pointer;margin-bottom:12px;">Escanear con IA [ENTER]</button><br/>
    <img src="/video" style="max-width:100%;border:2px solid #333;"/>
    <script>
        document.addEventListener('keydown', function(e) {
            if (e.key === 'Enter') {
                fetch('/scan', {method: 'POST'});
            }
        });
    </script>
</body>
</html>'''


@app.route('/calibrate', methods=['POST', 'GET'])
def calibrate_endpoint():
    ok = calibrar_base()
    return jsonify({"status": "ok" if ok else "error"})


@app.route('/scan', methods=['POST', 'GET'])
def scan_endpoint():
    medir_paquete_actual()
    return jsonify({"status": "ok"})


@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    threading.Thread(target=camera_worker, daemon=True).start()
    threading.Thread(target=console_listener, daemon=True).start()
    app.run(host='0.0.0.0', port=5000)