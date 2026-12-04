import sys
import os
import glob
import base64
import struct
import select
import threading
import time
from datetime import datetime
import urllib.request
import pyrealsense2 as rs
import numpy as np
import cv2
from flask import Flask, Response, jsonify, send_from_directory, request

app = Flask(__name__)

# --- CONFIGURACIÓN CÁMARA E IA ---
MAX_DISTANCE_M = 2.2
MIN_DISTANCE_M = 0.25
AI_CONFIDENCE = 0.25
MODEL_PATH = "./yolov5n.onnx"
MODEL_URL = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx"
CAPTURES_DIR = "./capturas_paquetes"

# Crear carpeta para guardar las fotos reales de los paquetes
os.makedirs(CAPTURES_DIR, exist_ok=True)

# Zona de trabajo (ROI) sobre la plataforma 14x14" de la Ultegra 2
ROI_X1, ROI_Y1 = 98, 65
ROI_X2, ROI_Y2 = 432, 422

# --- CONFIGURACIÓN DE INTEGRACIÓN TMS ---
TMS_API_TOKEN = os.getenv("TMS_API_TOKEN", "stLH7U7PkIOPyNV6BXPN9XQvwVIw9E6jNQ6y3tTX0GFWYzXFtgHLxlnhLkl4")



# --- CONFIGURACIÓN BALANZA FAIRBANKS ULTEGRA 2 (USB HID) ---
FAIRBANKS_VID = "00000B67"
FAIRBANKS_PID = "0000555E"


def encontrar_hidraw_ultegra2():
    """Busca automáticamente el /dev/hidraw* correspondiente a Fairbanks Scales (0B67:555E)."""
    for uevent_path in sorted(glob.glob("/sys/class/hidraw/hidraw*/device/uevent")):
        try:
            with open(uevent_path, "r", errors="ignore") as f:
                contenido = f.read().upper()
                if FAIRBANKS_VID in contenido or "FAIRBANKS" in contenido:
                    hid_name = uevent_path.split("/")[4]
                    dev_path = f"/dev/{hid_name}"
                    if os.path.exists(dev_path):
                        return dev_path
        except Exception:
            continue
    return None


def leer_peso_ultegra2(timeout_sec=0.8):
    """Lee la trama HID de 6 bytes de la Ultegra 2 y devuelve (peso_kg, peso_lb, estado_str, puerto)."""
    dev_path = encontrar_hidraw_ultegra2()
    if not dev_path:
        return 0.0, 0.0, "SIN_BALANZA_USB", None

    try:
        fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            while True:
                r, _, _ = select.select([fd], [], [], 0.01)
                if r:
                    os.read(fd, 64)
                else:
                    break

            r, _, _ = select.select([fd], [], [], timeout_sec)
            if not r:
                return 0.0, 0.0, "TIMEOUT_LECTURA", dev_path

            data = os.read(fd, 6)
            if len(data) < 6:
                return 0.0, 0.0, "TRAMA_INCOMPLETA", dev_path

            report, status_code, unit_code, exp, raw_val = struct.unpack('<BBBbH', data[:6])
            valor = raw_val * (10 ** exp)

            estados_map = {
                1: "FALLO_BALANZA",
                2: "CERO",
                3: "EN_MOVIMIENTO",
                4: "ESTABLE",
                5: "BAJO_CERO",
                6: "SOBRECARGA_150LB",
                7: "NECESITA_CALIBRACION",
                8: "NECESITA_CERO"
            }
            estado_str = estados_map.get(status_code, f"ESTADO_{status_code}")

            if unit_code == 12:
                peso_lb = round(valor, 3)
                peso_kg = round(valor * 0.45359237, 3)
            elif unit_code == 3:
                peso_kg = round(valor, 3)
                peso_lb = round(valor / 0.45359237, 3)
            elif unit_code == 2:
                peso_kg = round(valor / 1000.0, 3)
                peso_lb = round(peso_kg / 0.45359237, 3)
            else:
                peso_lb = round(valor, 3)
                peso_kg = round(valor * 0.45359237, 3)

            return peso_kg, peso_lb, estado_str, dev_path
        finally:
            os.close(fd)

    except PermissionError:
        return 0.0, 0.0, f"SIN_PERMISO_EN_{dev_path}", dev_path
    except Exception as e:
        return 0.0, 0.0, f"ERROR_{e}", dev_path


# Descargar automáticamente YOLOv5n ONNX (7.5 MB) desde GitHub oficial si no existe
if not os.path.exists(MODEL_PATH):
    print("[IA] Descargando modelo ligero YOLOv5n ONNX (7.5 MB) desde GitHub...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("[IA] Modelo descargado correctamente.")

print("[IA] Cargando red neuronal YOLOv5n en OpenCV DNN (CPU)...")
net = cv2.dnn.readNetFromONNX(MODEL_PATH)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
print("[IA] Red neuronal lista.")

kg_init, lb_init, est_init, dev_init = leer_peso_ultegra2()
if dev_init:
    print(f"[Balanza Ultegra 2] Detectada en {dev_init} -> {kg_init:.3f} kg / {lb_init:.3f} lb ({est_init})")
else:
    print("[Balanza Ultegra 2] AVISO: No se encontró dispositivo Fairbanks HID al iniciar.")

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
last_payload_json = {}
cached_base_depth_m = None


def pixel_to_3d(x, y, depth_m):
    return np.array(rs.rs2_deproject_pixel_to_point(intrinsics, [float(x), float(y)], float(depth_m)))


def calibrar_base():
    global cached_base_depth_m
    with frame_lock:
        if latest_depth_image is None:
            return False
        depth_image = latest_depth_image.copy()

    roi_depth = depth_image[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    valid_depths = roi_depth[(roi_depth > MIN_DISTANCE_M) & (roi_depth < MAX_DISTANCE_M)]
    if len(valid_depths) > 40:
        cached_base_depth_m = float(np.median(valid_depths))
        print(f"[CALIBRACIÓN 3D OK] Distancia base Ultegra 2: {cached_base_depth_m:.3f} m")
    else:
        cached_base_depth_m = None
    return True


def encode_file_base64(filepath):
    """Convierte un archivo de imagen en string base64 para envío seguro en JSON."""
    if filepath and os.path.exists(filepath):
        try:
            with open(filepath, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        except Exception:
            return None
    return None

def camera_worker():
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
    orig_h, orig_w = roi_bgr.shape[:2]
    img_resized = cv2.resize(roi_bgr, (640, 640))
    blob = cv2.dnn.blobFromImage(img_resized, 1 / 255.0, (640, 640), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward()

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


def guardar_evidencia_fotografica(color_original, detected_items, alert_msg, status_code, peso_kg):
    """Guarda la foto original limpia y la foto con medidas dibujadas en ./capturas_paquetes."""
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

    if detected_items and status_code == "OK":
        item = detected_items[0]
        base_name = f"paquete_{timestamp_str}_{item['largo_cm']}x{item['ancho_cm']}x{item['alto_cm']}cm_{peso_kg:.2f}kg"
    else:
        base_name = f"escaneo_{timestamp_str}_{status_code}"

    path_original = os.path.join(CAPTURES_DIR, f"{base_name}_original.jpg")
    path_medida = os.path.join(CAPTURES_DIR, f"{base_name}_medida.jpg")

    # 1. Guardar foto limpia original sin ninguna marca encima
    cv2.imwrite(path_original, color_original)

    # 2. Dibujar anotaciones sobre una copia y guardar foto de verificación
    annotated = color_original.copy()
    cv2.rectangle(annotated, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), (0, 255, 255), 2)

    if alert_msg:
        cv2.rectangle(annotated, (15, 10), (625, 45), (0, 0, 200), -1)
        cv2.putText(annotated, alert_msg, (25, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    if detected_items:
        color_box = (0, 0, 255) if len(detected_items) > 1 else (0, 255, 0)
        for item in detected_items:
            cv2.drawContours(annotated, [item["box"]], 0, color_box, 3)
            cx, cy = item["center"]
            cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)
            cv2.rectangle(annotated, (max(5, cx - 145), max(5, cy - 22)), (cx + 150, cy + 5), (0, 0, 0), -1)
            cv2.putText(annotated, item["label"], (max(10, cx - 140), max(30, cy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, color_box, 2, cv2.LINE_AA)

    cv2.imwrite(path_medida, annotated)
    print(f"[FOTO GUARDADA] Original: {path_original} | Medida: {path_medida}")
    return path_original, path_medida


def medir_paquete_actual():
    """Captura dimensiones 3D con IA + peso USB HID + guarda fotos de evidencia."""
    global last_measurement, last_alert_message, last_payload_json
    with frame_lock:
        if latest_color_image is None or latest_depth_image is None:
            print("[AVISO] La cámara aún no ha capturado frames.")
            return {}
        color_image = latest_color_image.copy()
        depth_image = latest_depth_image.copy()

    # 1. Leer peso HID de la Ultegra 2
    peso_kg, peso_lb, estado_balanza, puerto_hid = leer_peso_ultegra2()

    # 2. Detectar paquete con IA
    roi_crop = color_image[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    detections = detectar_objetos_onnx(roi_crop)

    detected_items = []
    hand_detected = False

    for det in detections:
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

        obj_depths = depth_image[y1:y2, x1:x2]
        valid_obj = obj_depths[(obj_depths > MIN_DISTANCE_M) & (obj_depths < MAX_DISTANCE_M)]

        if len(valid_obj) > 10:
            top_distance_m = float(np.median(valid_obj))
        elif cached_base_depth_m is not None:
            top_distance_m = cached_base_depth_m - 0.05
        else:
            top_distance_m = 1.0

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
        label = f"{largo_cm:.1f}x{ancho_cm:.1f}x{alto_cm:.1f}cm | {peso_kg:.3f}kg"

        detected_items.append({
            "box": box_pts,
            "label": label,
            "center": (cx, cy),
            "largo_cm": largo_cm,
            "ancho_cm": ancho_cm,
            "alto_cm": alto_cm
        })

    alert_msg = ""
    status_code = "OK"
    if hand_detected:
        alert_msg = "ALERTA IA: Mano/Brazo detectado en la Ultegra 2"
        status_code = "ERROR_MANO"
    elif len(detected_items) > 1:
        alert_msg = f"ALERTA IA: {len(detected_items)} paquetes detectados juntos"
        status_code = "ERROR_MULTIPLES_CAJAS"
    elif estado_balanza == "EN_MOVIMIENTO":
        alert_msg = "ALERTA BALANZA: Peso estabilizando, espere..."
        status_code = "PESO_INESTABLE"
    elif not detected_items:
        status_code = "SIN_PAQUETE"

    # Guardar ambas fotos (original limpia y anotada)
    foto_orig, foto_med = guardar_evidencia_fotografica(
        color_image, detected_items, alert_msg, status_code, peso_kg
    )

    if detected_items and status_code == "OK":
        item = detected_items[0]
        payload = {
            "status": "OK",
            "largo_cm": item["largo_cm"],
            "ancho_cm": item["ancho_cm"],
            "alto_cm": item["alto_cm"],
            "peso_kg": peso_kg,
            "peso_lb": peso_lb,
            "balanza_estado": estado_balanza,
            "balanza_puerto": puerto_hid,
            "foto_original": foto_orig,
            "foto_medida": foto_med,
            "timestamp": int(time.time())
        }
        print(f"\n=======================================================")
        print(f"[MEDICIÓN COMPLETA] {item['largo_cm']} x {item['ancho_cm']} x {item['alto_cm']} cm | Peso: {peso_kg:.3f} kg ({peso_lb:.3f} lb) [{estado_balanza}]")
        print(f"=======================================================\n")
    else:
        payload = {
            "status": status_code,
            "mensaje": alert_msg or "No se detectó caja sobre la Ultegra 2",
            "peso_kg": peso_kg,
            "peso_lb": peso_lb,
            "balanza_estado": estado_balanza,
            "balanza_puerto": puerto_hid,
            "foto_original": foto_orig,
            "foto_medida": foto_med,
            "timestamp": int(time.time())
        }
        print(f"\n[AVISO] Estado: {status_code} | Peso Ultegra 2: {peso_kg:.3f} kg ({peso_lb:.3f} lb) [{estado_balanza}]\n")

    with last_measurement_lock:
        last_measurement = detected_items
        last_alert_message = alert_msg
        last_payload_json = payload

    return payload


def console_listener():
    time.sleep(1.5)
    calibrar_base()
    print("\n" + "=" * 55)
    print(" DIMENSIONADOR + BALANZA ULTEGRA 2 HID LISTO")
    print(f" Fotos guardadas en: {os.path.abspath(CAPTURES_DIR)}")
    print(" Presione [ENTER] para medir, pesar y guardar foto.")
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
                cv2.rectangle(output, (max(5, cx - 145), max(5, cy - 22)), (cx + 150, cy + 5), (0, 0, 0), -1)
                cv2.putText(output, item["label"], (max(10, cx - 140), max(30, cy)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, color_box, 2, cv2.LINE_AA)
        elif not alert_msg:
            cv2.putText(output, "Coloque caja en Ultegra 2 y presione [ENTER]", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        _, buffer = cv2.imencode('.jpg', output)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)


@app.route('/')
def index():
    return '''<html>
<body style="background:#111;color:#fff;font-family:sans-serif;text-align:center;">
    <h3>Dimensionador 3D + Balanza Ultegra 2 (USB HID)</h3>
    <button onclick="fetch('/calibrate', {method:'POST'})" style="padding:10px 18px;font-size:15px;background:#007bff;color:#fff;border:none;border-radius:4px;cursor:pointer;margin-right:10px;margin-bottom:12px;">Calibrar Altura Base</button>
    <button onclick="fetch('/scan', {method:'POST'})" style="padding:10px 22px;font-size:15px;background:#28a745;color:#fff;border:none;border-radius:4px;cursor:pointer;margin-right:10px;margin-bottom:12px;">Medir + Pesar + Guardar Foto [ENTER]</button>
    <button onclick="fetch('/test-balanza').then(r=>r.json()).then(d=>alert(JSON.stringify(d, null, 2)))" style="padding:10px 18px;font-size:15px;background:#6c757d;color:#fff;border:none;border-radius:4px;cursor:pointer;margin-right:10px;margin-bottom:12px;">Probar Balanza HID</button>
    <a href="/fotos" target="_blank" style="padding:10px 18px;font-size:15px;background:#fd7e14;color:#fff;text-decoration:none;border-radius:4px;display:inline-block;margin-bottom:12px;">Ver Fotos Guardadas</a><br/>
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


@app.route('/fotos')
def listar_fotos():
    """Galería rápida en el navegador para revisar las fotos reales guardadas."""
    archivos = sorted(os.listdir(CAPTURES_DIR), reverse=True)
    html = '<html><body style="background:#111;color:#fff;font-family:sans-serif;padding:20px;">'
    html += '<h2>Fotos Guardadas de Paquetes</h2><div style="display:flex;flex-wrap:wrap;gap:16px;">'
    for f in archivos:
        if f.endswith('.jpg'):
            html += f'<div style="background:#222;padding:10px;border-radius:6px;max-width:320px;">'
            html += f'<img src="/capturas/{f}" style="width:100%;border-radius:4px;"/><p style="font-size:12px;word-break:break-all;">{f}</p></div>'
    html += '</div></body></html>'
    return html


@app.route('/capturas/<path:filename>')
def servir_captura(filename):
    return send_from_directory(CAPTURES_DIR, filename)


@app.route('/test-balanza', methods=['GET'])
def test_balanza_endpoint():
    kg, lb, estado, puerto = leer_peso_ultegra2()
    return jsonify({
        "puerto_hid": puerto,
        "peso_kg": kg,
        "peso_lb": lb,
        "estado": estado
    })


@app.route('/calibrate', methods=['POST', 'GET'])
def calibrate_endpoint():
    ok = calibrar_base()
    return jsonify({"status": "ok" if ok else "error"})


@app.route('/scan', methods=['POST', 'GET'])
def scan_endpoint():
    payload = medir_paquete_actual()
    return jsonify(payload)


@app.route('/api/tms/dimensionar', methods=['POST', 'GET'])
def tms_dimensionar_endpoint():
    """
    Endpoint para disparar la medición desde el TMS.
    Valida el token y devuelve el JSON con peso, dimensiones y fotos en Base64.
    """
    auth_header = request.headers.get('Authorization', '')
    token = None
    if auth_header.startswith("Bearer "):
        token = auth_header.split(" ", 1)[1].strip()
    elif auth_header:
        token = auth_header.strip()

    if not token:
        token = request.headers.get('X-API-TOKEN') or request.args.get('token')

    if token != TMS_API_TOKEN:
        return jsonify({
            "status": "ERROR_AUTH",
            "message": "Token de autorización inválido o ausente para TMS"
        }), 401

    req_data = request.get_json(silent=True) or {}
    guia_id = req_data.get('guia_id') or request.args.get('guia_id')

    # Ejecutar la medición y pesaje en tiempo real
    payload = medir_paquete_actual()
    response_data = dict(payload)

    # Incorporar fotos en Base64 para el consumo directo del TMS
    if payload.get("foto_medida"):
        response_data["foto_medida_base64"] = encode_file_base64(payload.get("foto_medida"))
    if payload.get("foto_original"):
        response_data["foto_original_base64"] = encode_file_base64(payload.get("foto_original"))

    if guia_id:
        response_data["guia_id"] = guia_id

    # Cálculos derivados para logística
    if response_data.get("status") == "OK":
        largo = response_data.get("largo_cm", 0.0)
        ancho = response_data.get("ancho_cm", 0.0)
        alto = response_data.get("alto_cm", 0.0)
        response_data["volumen_cm3"] = round(largo * ancho * alto, 2)
        response_data["peso_volumetrico_kg"] = round((largo * ancho * alto) / 5000.0, 3)

    return jsonify(response_data)

@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    threading.Thread(target=camera_worker, daemon=True).start()
    threading.Thread(target=console_listener, daemon=True).start()
    app.run(host='0.0.0.0', port=5000)