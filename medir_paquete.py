import sys
import os
import json
import glob
import base64
import struct
import select
import threading
import time
from datetime import datetime
import urllib.request
import urllib.error
import pyrealsense2 as rs
import numpy as np
import cv2
import onnxruntime as ort
from flask import Flask, Response, jsonify, send_from_directory, request

app = Flask(__name__)
app.json.sort_keys = False

# --- CONFIGURACIÓN CÁMARA E IA (MOBILESAM + GUARDIA YOLOv5n) ---
MAX_DISTANCE_M = 2.2
MIN_DISTANCE_M = 0.25
AI_CONFIDENCE = 0.35

YOLO_PATH = "./yolov5n.onnx"
YOLO_URL = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx"

SAM_ENCODER_PATH = "./mobile_sam_encoder.onnx"
SAM_DECODER_PATH = "./mobile_sam_decoder.onnx"
SAM_ENCODER_URL = "https://huggingface.co/Acly/MobileSAM/resolve/main/mobile_sam_image_encoder.onnx"
SAM_DECODER_URL = "https://huggingface.co/Acly/MobileSAM/resolve/main/sam_mask_decoder_single.onnx"

CAPTURES_DIR = "./capturas_paquetes"
CALIBRATION_PATH = "./calibracion_base.json"
REF_COLOR_PATH = "./calibracion_fondo.png"
REF_DEPTH_PATH = "./calibracion_profundidad.npy"
os.makedirs(CAPTURES_DIR, exist_ok=True)

# Coordenadas por defecto de la zona de trabajo (640x480)
ROI_X1, ROI_Y1 = 220, 140
ROI_X2, ROI_Y2 = 460, 360

# --- CONFIGURACIÓN DE INTEGRACIÓN TMS ---
TMS_API_TOKEN = os.getenv("TMS_API_TOKEN", "stLH7U7PkIOPyNV6BXPN9XQvwVIw9E6jNQ6y3tTX0GFWYzXFtgHLxlnhLkl4")
TMS_WEBHOOK_URL = os.getenv("TMS_WEBHOOK_URL", "")  # Ej: "http://localhost:8000/api/webhook/dimensionador"

# --- CONFIGURACIÓN BALANZA FAIRBANKS ULTEGRA 2 (USB HID) ---
FAIRBANKS_VID = "00000B67"
FAIRBANKS_PID = "0000555E"

ref_color_full = None
ref_depth_full = None


def guardar_calibracion_disco(base_depth_m, color_img, depth_img):
    """Guarda el rectángulo ROI, la altura del plato de la balanza, el fondo RGB y la profundidad 3D."""
    global ref_color_full, ref_depth_full
    ref_color_full = color_img.copy()
    ref_depth_full = depth_img.copy()

    cv2.imwrite(REF_COLOR_PATH, ref_color_full)
    np.save(REF_DEPTH_PATH, ref_depth_full)

    data = {
        "base_depth_m": float(base_depth_m),
        "fecha_calibracion": datetime.now().isoformat(),
        "roi": [int(ROI_X1), int(ROI_Y1), int(ROI_X2), int(ROI_Y2)]
    }
    with open(CALIBRATION_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"[CALIBRACIÓN GUARDADA] ROI: {data['roi']} | Plato balanza: {base_depth_m:.3f} m")


def cargar_calibracion_disco():
    """Recupera la calibración, coordenadas ROI e imágenes de referencia guardadas en disco."""
    global ROI_X1, ROI_Y1, ROI_X2, ROI_Y2, ref_color_full, ref_depth_full
    if os.path.exists(REF_COLOR_PATH):
        ref_color_full = cv2.imread(REF_COLOR_PATH)
    if os.path.exists(REF_DEPTH_PATH):
        try:
            ref_depth_full = np.load(REF_DEPTH_PATH)
        except Exception:
            ref_depth_full = None

    if os.path.exists(CALIBRATION_PATH):
        try:
            with open(CALIBRATION_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                roi = data.get("roi")
                if roi and len(roi) == 4:
                    ROI_X1, ROI_Y1, ROI_X2, ROI_Y2 = map(int, roi)
                val = data.get("base_depth_m")
                if val is not None:
                    print(f"[PERSISTENCIA] Calibración recuperada: {val:.3f} m | ROI: ({ROI_X1},{ROI_Y1})-({ROI_X2},{ROI_Y2})")
                    return float(val)
        except Exception as e:
            print(f"[AVISO] No se pudo leer calibración previa: {e}")
    return None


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


# Descargar modelos si no existen
if not os.path.exists(YOLO_PATH):
    print("[IA] Descargando YOLOv5n (guardia de seguridad)...")
    urllib.request.urlretrieve(YOLO_URL, YOLO_PATH)

if not os.path.exists(SAM_ENCODER_PATH):
    print("[IA] Descargando MobileSAM Encoder (15 MB)...")
    urllib.request.urlretrieve(SAM_ENCODER_URL, SAM_ENCODER_PATH)

if not os.path.exists(SAM_DECODER_PATH):
    print("[IA] Descargando MobileSAM Decoder (16 MB)...")
    urllib.request.urlretrieve(SAM_DECODER_URL, SAM_DECODER_PATH)

print("[IA] Cargando MobileSAM + YOLOv5n en CPU...")
yolo_net = cv2.dnn.readNetFromONNX(YOLO_PATH)
yolo_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
yolo_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

sam_encoder = ort.InferenceSession(SAM_ENCODER_PATH, providers=["CPUExecutionProvider"])
sam_decoder = ort.InferenceSession(SAM_DECODER_PATH, providers=["CPUExecutionProvider"])
print("[IA] Modelos listos.")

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
cached_base_depth_m = cargar_calibracion_disco()


def pixel_to_3d(x, y, depth_m):
    return np.array(rs.rs2_deproject_pixel_to_point(intrinsics, [float(x), float(y)], float(depth_m)))


def capturar_profundidad_promediada(n_frames=5):
    """Toma la mediana pixel a pixel de varios frames consecutivos para eliminar fluctuación LiDAR."""
    depth_stack = []
    color_snap = None
    for _ in range(n_frames):
        with frame_lock:
            if latest_color_image is not None and latest_depth_image is not None:
                color_snap = latest_color_image.copy()
                depth_stack.append(latest_depth_image.copy())
        time.sleep(0.03)

    if not depth_stack or color_snap is None:
        return None, None
    return color_snap, np.median(np.stack(depth_stack, axis=0), axis=0)


def ejecutar_mobilesam_en_imagen(img_bgr, pos_points, neg_points):
    """Ejecuta MobileSAM ONNX sobre la imagen RGB dentro del ROI."""
    orig_h, orig_w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    enc_inp = sam_encoder.get_inputs()[0]
    enc_in_name = enc_inp.name
    expected_rank = len(enc_inp.shape)

    scale = 1024.0 / max(orig_h, orig_w)
    new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))

    if expected_rank == 3:
        input_tensor = img_rgb.astype(np.float32)
        pt_scale_x = 1.0
        pt_scale_y = 1.0
    else:
        resized = cv2.resize(img_rgb, (new_w, new_h))
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        norm_img = (resized.astype(np.float32) - mean) / std
        padded = np.zeros((1024, 1024, 3), dtype=np.float32)
        padded[:new_h, :new_w, :] = norm_img
        input_tensor = np.transpose(padded, (2, 0, 1))[None, ...]
        pt_scale_x = scale
        pt_scale_y = scale

    image_embeddings = sam_encoder.run(None, {enc_in_name: input_tensor})[0]

    coords = []
    labels = []
    for px, py in pos_points:
        coords.append([px * pt_scale_x, py * pt_scale_y])
        labels.append(1.0)
    for nx, ny in neg_points:
        coords.append([nx * pt_scale_x, ny * pt_scale_y])
        labels.append(0.0)

    point_coords = np.array([coords], dtype=np.float32)
    point_labels = np.array([labels], dtype=np.float32)

    dec_inputs = {
        "image_embeddings": image_embeddings,
        "point_coords": point_coords,
        "point_labels": point_labels,
        "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
        "has_mask_input": np.zeros((1,), dtype=np.float32),
        "orig_im_size": np.array([orig_h, orig_w], dtype=np.float32)
    }

    valid_names = {inp.name for inp in sam_decoder.get_inputs()}
    filtered_inputs = {k: v for k, v in dec_inputs.items() if k in valid_names}

    outputs = sam_decoder.run(None, filtered_inputs)
    masks = outputs[0]
    if masks.ndim == 4:
        mask_2d = masks[0, 0] if masks.shape[1] == 1 else masks[0, np.argmax(outputs[1][0])]
    elif masks.ndim == 3:
        mask_2d = masks[0]
    else:
        mask_2d = masks

    if mask_2d.shape != (orig_h, orig_w):
        mask_2d = cv2.resize(mask_2d.astype(np.float32), (orig_w, orig_h))

    binary_mask = (mask_2d > 0.0).astype(np.uint8) * 255
    return cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def calibrar_base(manual_roi=None):
    """
    Calibra el rectángulo amarillo, captura el fondo limpio RGB + 3D promediado y detecta
    la distancia exacta al plato oscuro de la Ultegra 2.
    """
    global cached_base_depth_m, ROI_X1, ROI_Y1, ROI_X2, ROI_Y2
    color_image, depth_image = capturar_profundidad_promediada(n_frames=6)
    if color_image is None or depth_image is None:
        return False

    if manual_roi is not None and len(manual_roi) == 4:
        x1, y1, x2, y2 = map(int, manual_roi)
        ROI_X1 = max(0, min(x1, x2))
        ROI_Y1 = max(0, min(y1, y2))
        ROI_X2 = min(639, max(x1, x2))
        ROI_Y2 = min(479, max(y1, y2))

    roi_depth = depth_image[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    roi_color = color_image[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    valid_depths = roi_depth[(roi_depth > MIN_DISTANCE_M) & (roi_depth < MAX_DISTANCE_M)]

    if len(valid_depths) > 20:
        gray_roi = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
        dark_platform = (gray_roi < 95) & (roi_depth > MIN_DISTANCE_M) & (roi_depth < MAX_DISTANCE_M)
        if np.count_nonzero(dark_platform) > 100:
            cached_base_depth_m = float(np.median(roi_depth[dark_platform]))
        else:
            cached_base_depth_m = float(np.percentile(valid_depths, 35))

        guardar_calibracion_disco(cached_base_depth_m, color_image, depth_image)
        print(f"[CALIBRACIÓN FONDO OK] ROI: ({ROI_X1}, {ROI_Y1}) -> ({ROI_X2}, {ROI_Y2}) | Plato balanza: {cached_base_depth_m:.3f} m")
        return True
    return False


def encode_file_base64(filepath):
    if filepath and os.path.exists(filepath):
        try:
            with open(filepath, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        except Exception:
            return None
    return None


def enviar_a_tms_webhook(payload_completo):
    """Envía en segundo plano los datos y ambas fotos (Base64) al endpoint configurado en TMS_WEBHOOK_URL."""
    url = os.getenv("TMS_WEBHOOK_URL", TMS_WEBHOOK_URL).strip()
    if not url:
        return

    def _post_worker():
        try:
            body = json.dumps(payload_completo).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {TMS_API_TOKEN}"
                },
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                resp_text = resp.read().decode("utf-8", errors="ignore")
                print(f"[TMS WEBHOOK OK] HTTP {resp.status} -> {resp_text[:180]}")
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            print(f"[TMS WEBHOOK ERROR HTTP {e.code}] {err_body[:180]}")
        except Exception as e:
            print(f"[TMS WEBHOOK ERROR] No se pudo enviar a {url}: {e}")

    threading.Thread(target=_post_worker, daemon=True).start()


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


def detectar_mano_yolo(roi_bgr):
    """Usa YOLOv5n exclusivamente para detectar si metieron una mano/brazo (class_id 0)."""
    img_resized = cv2.resize(roi_bgr, (640, 640))
    blob = cv2.dnn.blobFromImage(img_resized, 1 / 255.0, (640, 640), swapRB=True, crop=False)
    yolo_net.setInput(blob)
    outputs = yolo_net.forward()

    predictions = np.squeeze(outputs)
    predictions = predictions[predictions[:, 4] > AI_CONFIDENCE]
    if len(predictions) == 0:
        return False

    class_scores = predictions[:, 5:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = predictions[:, 4] * np.max(class_scores, axis=1)
    return bool(np.any((class_ids == 0) & (scores > AI_CONFIDENCE)))


def encontrar_semilla_y_mascara_precisa(roi_bgr, roi_depth):
    """
    Detecta tanto cajas pequeñas como cajas XL que ocupan hasta el 96% del ROI:
    - Une diferencia RGB contra el fondo calibrado + elevación 3D.
    - Coloca puntos negativos dinámicamente solo en los píxeles libres alrededor de la caja
      (nunca en esquinas fijas donde podría estar apoyada una caja grande).
    """
    h, w = roi_bgr.shape[:2]
    valid_mask = (roi_depth > MIN_DISTANCE_M) & (roi_depth < MAX_DISTANCE_M)

    # 1. Diferencia RGB contra fondo calibrado
    if ref_color_full is not None and ref_color_full.shape[:2] == (480, 640):
        ref_crop = ref_color_full[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
        blur_curr = cv2.GaussianBlur(roi_bgr, (7, 7), 0)
        blur_ref = cv2.GaussianBlur(ref_crop, (7, 7), 0)

        lab_curr = cv2.cvtColor(blur_curr, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_ref = cv2.cvtColor(blur_ref, cv2.COLOR_BGR2LAB).astype(np.float32)

        border_diff = np.concatenate([
            (lab_curr[0, :, 0] - lab_ref[0, :, 0]),
            (lab_curr[-1, :, 0] - lab_ref[-1, :, 0]),
            (lab_curr[:, 0, 0] - lab_ref[:, 0, 0]),
            (lab_curr[:, -1, 0] - lab_ref[:, -1, 0])
        ])
        l_offset = float(np.median(border_diff))
        diff_l = np.abs((lab_curr[:, :, 0] - l_offset) - lab_ref[:, :, 0]) * 0.55
        diff_ab = np.linalg.norm(lab_curr[:, :, 1:] - lab_ref[:, :, 1:], axis=2) * 1.8
        total_diff = diff_l + diff_ab
        _, vis_mask = cv2.threshold(np.clip(total_diff, 0, 255).astype(np.uint8), 26, 255, cv2.THRESH_BINARY)
    else:
        lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
        m = max(6, min(12, h // 8, w // 8))
        sample_pts = np.vstack([
            lab[2:m, 2:w-2].reshape(-1, 3),
            lab[h-m:h-2, 2:w-2].reshape(-1, 3),
            lab[2:h-2, 2:m].reshape(-1, 3),
            lab[2:h-2, w-m:w-2].reshape(-1, 3)
        ])
        bg_color = np.median(sample_pts, axis=0)
        diff = np.linalg.norm(lab.astype(np.float32) - bg_color.astype(np.float32), axis=2)
        _, vis_mask = cv2.threshold(diff.astype(np.uint8), 26, 255, cv2.THRESH_BINARY)

    # 2. Máscara 3D contra el mapa calibrado
    elev_mask = np.zeros((h, w), dtype=np.uint8)
    has_ref_depth = ref_depth_full is not None and ref_depth_full.shape == (480, 640)
    if has_ref_depth:
        ref_d_crop = ref_depth_full[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
        valid_both = valid_mask & (ref_d_crop > MIN_DISTANCE_M) & (ref_d_crop < MAX_DISTANCE_M)
        elevated = ((ref_d_crop - roi_depth) > 0.015) & valid_both
        elev_mask = (elevated.astype(np.uint8)) * 255
    elif np.count_nonzero(valid_mask) >= 30 and cached_base_depth_m is not None:
        elevated = ((cached_base_depth_m - roi_depth) > 0.015) & valid_mask
        elev_mask = (elevated.astype(np.uint8)) * 255

    vis_mask = cv2.morphologyEx(vis_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    elev_mask = cv2.morphologyEx(elev_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    combined_mask = cv2.bitwise_or(vis_mask, elev_mask)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = h * w
    valid_cnts = [c for c in contours if 350 < cv2.contourArea(c) < (roi_area * 0.96)]

    if not valid_cnts:
        return None, [], 0, combined_mask

    roi_cx, roi_cy = w / 2.0, h / 2.0

    def score_contorno(c):
        area = cv2.contourArea(c)
        M_c = cv2.moments(c)
        if M_c["m00"] == 0:
            return area
        cx_c = M_c["m10"] / M_c["m00"]
        cy_c = M_c["m01"] / M_c["m00"]
        dist = np.hypot(cx_c - roi_cx, cy_c - roi_cy)
        return area / (1.0 + (dist / 60.0))

    biggest = max(valid_cnts, key=score_contorno)
    max_area = cv2.contourArea(biggest)
    real_packages = [c for c in valid_cnts if cv2.contourArea(c) >= (max_area * 0.35)]

    obj_only = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(obj_only, [biggest], -1, 255, -1)
    obj_depths = roi_depth[(obj_only == 255) & valid_mask]

    if len(obj_depths) > 20 and cached_base_depth_m is not None and max_area < (roi_area * 0.55):
        top_d = float(np.percentile(obj_depths, 25))
        box_height_m = cached_base_depth_m - top_d
        if box_height_m > 0.030:
            plateau = (roi_depth <= (top_d + 0.025)) & (obj_only == 255) & valid_mask
            plateau_mask = (plateau.astype(np.uint8)) * 255
            plateau_mask = cv2.morphologyEx(plateau_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            plateau_mask = cv2.morphologyEx(plateau_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            p_cnts, _ = cv2.findContours(plateau_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if p_cnts and cv2.contourArea(max(p_cnts, key=cv2.contourArea)) > 350:
                biggest = max(p_cnts, key=cv2.contourArea)
                combined_mask = plateau_mask

    M = cv2.moments(biggest)
    if M["m00"] == 0:
        return None, [], 0, combined_mask

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    free_bg = (combined_mask == 0).astype(np.uint8) * 255
    free_bg_safe = cv2.erode(free_bg, np.ones((5, 5), np.uint8), iterations=1)
    fy, fx = np.where(free_bg_safe > 0)
    if len(fx) == 0:
        fy, fx = np.where(free_bg > 0)

    neg_points = []
    if len(fx) >= 4:
        num_pts = min(10, len(fx))
        idxs = np.linspace(0, len(fx) - 1, num_pts, dtype=int)
        for idx in idxs:
            neg_points.append((int(fx[idx]), int(fy[idx])))

    return (cx, cy), neg_points, len(real_packages), combined_mask


def segmentar_paquete_mobilesam(roi_bgr, seed_xy, neg_points, fallback_mask):
    """
    Ejecuta MobileSAM y acepta paquetes de hasta el 96% del ROI (cajas grandes XL),
    ajustando el rectángulo mínimo exterior.
    """
    orig_h, orig_w = roi_bgr.shape[:2]
    roi_area = orig_h * orig_w

    sam_mask = ejecutar_mobilesam_en_imagen(roi_bgr, [seed_xy], neg_points)

    allowed_zone = cv2.dilate(fallback_mask, np.ones((9, 9), np.uint8), iterations=1)
    refined_mask = cv2.bitwise_and(sam_mask, allowed_zone)
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sam_target = None
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(c)
        if 350 < area < (roi_area * 0.96):
            if cv2.pointPolygonTest(c, (float(seed_xy[0]), float(seed_xy[1])), False) >= 0:
                sam_target = c
                break

    fb_contours, _ = cv2.findContours(fallback_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_fb = [c for c in fb_contours if 350 < cv2.contourArea(c) < (roi_area * 0.96)]
    fb_target = max(valid_fb, key=cv2.contourArea) if valid_fb else None

    if sam_target is not None and fb_target is not None:
        biggest = sam_target if cv2.contourArea(sam_target) >= (cv2.contourArea(fb_target) * 0.85) else fb_target
    elif sam_target is not None:
        biggest = sam_target
    elif fb_target is not None:
        biggest = fb_target
    else:
        return None

    cnt_global = biggest + np.array([[[ROI_X1, ROI_Y1]]])
    rect = cv2.minAreaRect(cnt_global)
    return np.int32(cv2.boxPoints(rect))


def guardar_evidencia_fotografica(color_original, detected_items, alert_msg, status_code, peso_kg):
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

    if detected_items and status_code == "OK":
        item = detected_items[0]
        base_name = f"paquete_{timestamp_str}_{item['largo_cm']}x{item['ancho_cm']}x{item['alto_cm']}cm_{peso_kg:.2f}kg"
    else:
        base_name = f"escaneo_{timestamp_str}_{status_code}"

    path_original = os.path.join(CAPTURES_DIR, f"{base_name}_original.jpg")
    path_medida = os.path.join(CAPTURES_DIR, f"{base_name}_medida.jpg")

    cv2.imwrite(path_original, color_original)

    annotated = color_original.copy()
    cv2.rectangle(annotated, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), (0, 255, 255), 2)

    top_offset = 10
    if alert_msg:
        cv2.rectangle(annotated, (10, 10), (630, 42), (0, 0, 200), -1)
        cv2.putText(annotated, alert_msg, (18, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
        top_offset = 48

    if detected_items:
        color_box = (0, 0, 255) if len(detected_items) > 1 else (0, 255, 0)
        for idx, item in enumerate(detected_items):
            cv2.drawContours(annotated, [item["box"]], 0, color_box, 3)
            cx, cy = item["center"]
            cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)

            y_box = top_offset + (idx * 34)
            (tw, th), _ = cv2.getTextSize(item["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
            cv2.rectangle(annotated, (10, y_box), (22 + tw, y_box + th + 12), (0, 0, 0), -1)
            cv2.rectangle(annotated, (10, y_box), (22 + tw, y_box + th + 12), color_box, 1)
            cv2.putText(annotated, item["label"], (16, y_box + th + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, color_box, 2, cv2.LINE_AA)

    cv2.imwrite(path_medida, annotated)
    print(f"[FOTO GUARDADA] Original: {path_original} | Medida: {path_medida}")
    return path_original, path_medida


def medir_paquete_actual(guia_id=None, enviar_webhook=True):
    global last_measurement, last_alert_message, last_payload_json
    color_image, depth_image = capturar_profundidad_promediada(n_frames=5)
    if color_image is None or depth_image is None:
        print("[AVISO] La cámara aún no ha capturado frames.")
        return {}

    peso_kg, peso_lb, estado_balanza, puerto_hid = leer_peso_ultegra2()

    roi_crop = color_image[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    roi_depth = depth_image[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    hand_detected = detectar_mano_yolo(roi_crop)
    seed_xy, neg_points, num_bultos, fallback_mask = encontrar_semilla_y_mascara_precisa(roi_crop, roi_depth)

    detected_items = []
    if not hand_detected and seed_xy is not None:
        box_pts = segmentar_paquete_mobilesam(roi_crop, seed_xy, neg_points, fallback_mask)
        if box_pts is not None:
            mask_poly = np.zeros(depth_image.shape, dtype=np.uint8)
            cv2.fillPoly(mask_poly, [box_pts], 255)
            obj_depths = depth_image[(mask_poly == 255) & (depth_image > MIN_DISTANCE_M) & (depth_image < MAX_DISTANCE_M)]

            if len(obj_depths) > 10:
                top_distance_m = float(np.median(obj_depths))
            elif cached_base_depth_m is not None:
                top_distance_m = cached_base_depth_m - 0.05
            else:
                top_distance_m = 1.0

            if cached_base_depth_m is not None:
                base_m = cached_base_depth_m
            elif ref_depth_full is not None and ref_depth_full.shape == (480, 640):
                ref_poly_depths = ref_depth_full[(mask_poly == 255) & (ref_depth_full > MIN_DISTANCE_M) & (ref_depth_full < MAX_DISTANCE_M)]
                base_m = float(np.percentile(ref_poly_depths, 25)) if len(ref_poly_depths) > 10 else top_distance_m
            else:
                base_m = top_distance_m

            alto_cm = round(max(0.5, (base_m - top_distance_m) * 100.0), 1)

            pts_3d = [pixel_to_3d(pt[0], pt[1], top_distance_m) for pt in box_pts]
            side_1_cm = np.linalg.norm(pts_3d[0] - pts_3d[1]) * 100.0
            side_2_cm = np.linalg.norm(pts_3d[1] - pts_3d[2]) * 100.0

            largo_cm = round(max(side_1_cm, side_2_cm), 1)
            ancho_cm = round(min(side_1_cm, side_2_cm), 1)

            cx = int(np.mean(box_pts[:, 0]))
            cy = int(np.mean(box_pts[:, 1]))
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
    elif num_bultos > 1:
        alert_msg = f"ALERTA IA: {num_bultos} paquetes detectados juntos"
        status_code = "ERROR_MULTIPLES_CAJAS"
    elif estado_balanza == "EN_MOVIMIENTO":
        alert_msg = "ALERTA BALANZA: Peso estabilizando, espere..."
        status_code = "PESO_INESTABLE"
    elif not detected_items:
        status_code = "SIN_PAQUETE"

    foto_orig, foto_med = guardar_evidencia_fotografica(
        color_image, detected_items, alert_msg, status_code, peso_kg
    )

    if detected_items:
        item = detected_items[0]
        largo_cm = item["largo_cm"]
        ancho_cm = item["ancho_cm"]
        alto_cm = item["alto_cm"]
        mensaje = alert_msg if alert_msg else "Medición y pesaje completados correctamente"
        print(f"\n=======================================================")
        print(f"[MEDICIÓN COMPLETA] {largo_cm} x {ancho_cm} x {alto_cm} cm | Peso: {peso_kg:.3f} kg ({peso_lb:.3f} lb) [{status_code}]")
        print(f"=======================================================\n")
    else:
        largo_cm = 0.0
        ancho_cm = 0.0
        alto_cm = 0.0
        mensaje = alert_msg or "No se detectó caja sobre la zona calibrada"
        print(f"\n[AVISO] Estado: {status_code} | Peso Ultegra 2: {peso_kg:.3f} kg ({peso_lb:.3f} lb) [{estado_balanza}]\n")

    volumen_cm3 = round(largo_cm * ancho_cm * alto_cm, 2)
    peso_volumetrico_kg = round(volumen_cm3 / 5000.0, 3)

    payload = {
        "guia_id": guia_id,
        "status": status_code,
        "mensaje": mensaje,
        "largo_cm": largo_cm,
        "ancho_cm": ancho_cm,
        "alto_cm": alto_cm,
        "volumen_cm3": volumen_cm3,
        "peso_kg": peso_kg,
        "peso_lb": peso_lb,
        "peso_volumetrico_kg": peso_volumetrico_kg,
        "balanza_estado": estado_balanza,
        "balanza_puerto": puerto_hid,
        "foto_original": foto_orig,
        "foto_medida": foto_med,
        "foto_original_nombre": os.path.basename(foto_orig),
        "foto_medida_nombre": os.path.basename(foto_med),
        "foto_original_base64": encode_file_base64(foto_orig),
        "foto_medida_base64": encode_file_base64(foto_med),
        "timestamp": int(time.time())
    }

    with last_measurement_lock:
        last_measurement = detected_items
        last_alert_message = alert_msg
        last_payload_json = payload

    if enviar_webhook:
        enviar_a_tms_webhook(payload)

    return payload


def console_listener():
    time.sleep(1.5)
    if cached_base_depth_m is None:
        calibrar_base()
    print("\n" + "=" * 55)
    print(" DIMENSIONADOR MOBILESAM (CAJAS S/M/L/XL) + ULTEGRA 2")
    print(f" ROI Activo: ({ROI_X1}, {ROI_Y1}) -> ({ROI_X2}, {ROI_Y2})")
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

        top_offset = 10
        if alert_msg:
            cv2.rectangle(output, (10, 10), (630, 42), (0, 0, 200), -1)
            cv2.putText(output, alert_msg, (18, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
            top_offset = 48

        if boxes_to_draw:
            color_box = (0, 0, 255) if len(boxes_to_draw) > 1 else (0, 255, 0)
            for idx, item in enumerate(boxes_to_draw):
                cv2.drawContours(output, [item["box"]], 0, color_box, 3)
                cx, cy = item["center"]
                cv2.circle(output, (cx, cy), 4, (0, 0, 255), -1)

                y_box = top_offset + (idx * 34)
                (tw, th), _ = cv2.getTextSize(item["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
                cv2.rectangle(output, (10, y_box), (22 + tw, y_box + th + 12), (0, 0, 0), -1)
                cv2.rectangle(output, (10, y_box), (22 + tw, y_box + th + 12), color_box, 1)
                cv2.putText(output, item["label"], (16, y_box + th + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, color_box, 2, cv2.LINE_AA)
        elif not alert_msg:
            cv2.putText(output, "Coloque caja en Ultegra 2 y presione [ENTER]", (14, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        _, buffer = cv2.imencode('.jpg', output)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)


@app.route('/')
def index():
    return '''<html>
<body style="background:#111;color:#fff;font-family:sans-serif;text-align:center;">
    <h3>Dimensionador 3D (MobileSAM S/M/L/XL) + Balanza Ultegra 2 (USB HID)</h3>
    <div style="margin-bottom:12px;">
        <button id="btnManual" onclick="activarModoManual()" style="padding:10px 18px;font-size:15px;background:#e0a800;color:#000;font-weight:bold;border:none;border-radius:4px;cursor:pointer;margin-right:8px;">Calibrar Manualmente (Dibujar Zona y Fondo)</button>
        <button onclick="fetch('/calibrate', {method:'POST'}).then(r=>r.json()).then(d=>alert('Fondo y altura recalibrados en zona: ' + JSON.stringify(d.roi)))" style="padding:10px 18px;font-size:15px;background:#007bff;color:#fff;border:none;border-radius:4px;cursor:pointer;margin-right:8px;">Recalibrar Fondo Actual</button>
        <button onclick="fetch('/scan', {method:'POST'})" style="padding:10px 22px;font-size:15px;background:#28a745;color:#fff;border:none;border-radius:4px;cursor:pointer;margin-right:8px;">Medir + Pesar + Foto [ENTER]</button>
        <button onclick="fetch('/test-balanza').then(r=>r.json()).then(d=>alert(JSON.stringify(d, null, 2)))" style="padding:10px 18px;font-size:15px;background:#6c757d;color:#fff;border:none;border-radius:4px;cursor:pointer;margin-right:8px;">Probar Balanza HID</button>
        <a href="/fotos" target="_blank" style="padding:10px 18px;font-size:15px;background:#fd7e14;color:#fff;text-decoration:none;border-radius:4px;display:inline-block;">Ver Fotos Guardadas</a>
    </div>
    <p id="instruccionManual" style="display:none;color:#ffd700;font-weight:bold;font-size:15px;margin:6px 0;">
        MODO CALIBRACIÓN MANUAL ACTIVO (BALANZA VACÍA): Dibuja el rectángulo cubriendo toda el área donde irán las cajas grandes.
    </p>
    <div style="position:relative;display:inline-block;">
        <img id="stream" src="/video" draggable="false" style="max-width:100%;border:2px solid #333;user-select:none;"/>
        <canvas id="overlayCanvas" width="640" height="480" style="position:absolute;top:0;left:0;width:100%;height:100%;display:none;cursor:crosshair;"></canvas>
    </div>
    <script>
        let modoManual = false;
        let dibujando = false;
        let startX = 0, startY = 0;

        const canvas = document.getElementById('overlayCanvas');
        const ctx = canvas.getContext('2d');
        const instruccion = document.getElementById('instruccionManual');
        const btnManual = document.getElementById('btnManual');

        function activarModoManual() {
            modoManual = !modoManual;
            if (modoManual) {
                canvas.style.display = 'block';
                instruccion.style.display = 'block';
                btnManual.innerText = 'Cancelar Selección Manual';
                btnManual.style.background = '#dc3545';
                btnManual.style.color = '#fff';
                ctx.clearRect(0, 0, canvas.width, canvas.height);
            } else {
                canvas.style.display = 'none';
                instruccion.style.display = 'none';
                btnManual.innerText = 'Calibrar Manualmente (Dibujar Zona y Fondo)';
                btnManual.style.background = '#e0a800';
                btnManual.style.color = '#000';
            }
        }

        function getCoords(e) {
            const rect = canvas.getBoundingClientRect();
            return {
                x: Math.round((e.clientX - rect.left) * (640 / rect.width)),
                y: Math.round((e.clientY - rect.top) * (480 / rect.height))
            };
        }

        canvas.addEventListener('mousedown', (e) => {
            if (!modoManual) return;
            dibujando = true;
            const pos = getCoords(e);
            startX = pos.x;
            startY = pos.y;
        });

        canvas.addEventListener('mousemove', (e) => {
            if (!dibujando) return;
            const pos = getCoords(e);
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.strokeStyle = '#00ff00';
            ctx.lineWidth = 3;
            ctx.strokeRect(startX, startY, pos.x - startX, pos.y - startY);
        });

        canvas.addEventListener('mouseup', (e) => {
            if (!dibujando) return;
            dibujando = false;
            const pos = getCoords(e);
            const x1 = Math.min(startX, pos.x);
            const y1 = Math.min(startY, pos.y);
            const x2 = Math.max(startX, pos.x);
            const y2 = Math.max(startY, pos.y);

            if ((x2 - x1) < 20 || (y2 - y1) < 20) {
                alert('El rectángulo es muy pequeño.');
                return;
            }

            fetch('/calibrate', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({roi: [x1, y1, x2, y2]})
            })
            .then(r => r.json())
            .then(d => {
                activarModoManual();
                if (d.status === 'ok') {
                    alert('¡Zona y fondo guardados!\\nRectángulo: [' + d.roi.join(', ') + ']\\nPlato balanza: ' + d.base_depth_m.toFixed(3) + ' m');
                } else {
                    alert('Error al calibrar profundidad 3D.');
                }
            });
        });

        document.addEventListener('keydown', function(e) {
            if (e.key === 'Enter' && !modoManual) {
                fetch('/scan', {method: 'POST'});
            }
        });
    </script>
</body>
</html>'''


@app.route('/fotos')
def listar_fotos():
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
    req_data = request.get_json(silent=True) or {}
    manual_roi = req_data.get('roi')
    ok = calibrar_base(manual_roi=manual_roi)
    return jsonify({
        "status": "ok" if ok else "error",
        "roi": [ROI_X1, ROI_Y1, ROI_X2, ROI_Y2],
        "base_depth_m": cached_base_depth_m
    })


@app.route('/scan', methods=['POST', 'GET'])
def scan_endpoint():
    req_data = request.get_json(silent=True) or {}
    guia_id = req_data.get('guia_id') or request.args.get('guia_id')
    payload = medir_paquete_actual(guia_id=guia_id, enviar_webhook=True)
    return jsonify(payload)


@app.route('/api/tms/dimensionar', methods=['POST', 'GET'])
def tms_dimensionar_endpoint():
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

    payload = medir_paquete_actual(guia_id=guia_id, enviar_webhook=True)
    return jsonify(payload)


@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    threading.Thread(target=camera_worker, daemon=True).start()
    threading.Thread(target=console_listener, daemon=True).start()
    app.run(host='0.0.0.0', port=5000)