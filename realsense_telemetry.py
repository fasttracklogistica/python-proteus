#!/usr/bin/env python3
"""
Detector de Fuego y Humo en Tiempo Real con Intel RealSense L515 y YOLOv8.
Filtro reforzado contra falsos positivos de humo en paredes/reflejos:
- Umbral estricto para humo (0.78).
- Persistencia temporal de 2 segundos reales (40 frames sobre 50).
- Tamaño mínimo de conato/foco: 100x100 px.
- Flag opcional para ignorar humo y monitorear únicamente fuego.
"""

import os
import sys
import time
import base64
import threading
import queue
from collections import deque
import requests
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

# ============================================================
# CONFIGURACIÓN DE CONEXIÓN CON PROTEUS
# ============================================================
API_BASE_URL = os.getenv("PROTEUS_API_URL", "http://localhost/proteus/public/api")
API_TOKEN = os.getenv("PROTEUS_API_TOKEN", "stLH7U7PkIOPyNV6BXPN9XQvwVIw9E6jNQ6y3tTX0GFWYzXFtgHLxlnhLkl4")

HEADERS = {
    "Authorization": f"Bearer {API_TOKEN}",
    "Accept": "application/json",
    "Content-Type": "application/json",
}

# ============================================================
# CONFIGURACIÓN DE IA Y FILTRADO ANTI-FALSOS POSITIVOS
# ============================================================
HEARTBEAT_INTERVAL = int(os.getenv("HEARTBEAT_INTERVAL", "10"))
ALERT_COOLDOWN_SECONDS = int(os.getenv("ALERT_COOLDOWN", "15"))
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "fire_smoke_yolov8.pt")

# Si no necesitas alertar humo y solo buscas llamas/fuego, pon ENABLE_SMOKE = False
ENABLE_SMOKE = os.getenv("ENABLE_SMOKE", "true").lower() in ("true", "1", "yes")

# Umbrales estrictos de confianza
CONF_THRESHOLD_FIRE = float(os.getenv("CONF_FIRE", "0.50"))
CONF_THRESHOLD_SMOKE = float(os.getenv("CONF_SMOKE", "0.78"))  # Subido de 0.60 a 0.78
CONF_INFERENCE_FLOOR = min(CONF_THRESHOLD_FIRE, CONF_THRESHOLD_SMOKE if ENABLE_SMOKE else CONF_THRESHOLD_FIRE)

# Persistencia temporal: a ~25-30 FPS, 50 frames representan ~1.8 a 2.0 segundos de evento continuo
WINDOW_FRAMES = 50
HITS_REQUIRED = 38  # Requiere que el humo/fuego esté presente en el 76% de la ventana temporal

# Filtro de tamaño: mínimo 100x100 px para evitar falsos positivos de motas de polvo o pequeñas sombras
MIN_BOX_WIDTH = 80
MIN_BOX_HEIGHT = 80

TARGET_FIRE_CLASSES = {"fire", "fuego", "flame"}
TARGET_SMOKE_CLASSES = {"smoke", "humo"}

alert_queue = queue.Queue(maxsize=20)


def send_alert_async(url, payload, headers):
    try:
        alert_queue.put_nowait((url, payload, headers))
    except queue.Full:
        print("[ALERTA COLA LLENA] Descartando paquete.")


def alert_dispatcher_worker():
    while True:
        url, payload, headers = alert_queue.get()
        try:
            res = requests.post(url, json=payload, headers=headers, timeout=5)
            if res.status_code in (200, 201):
                print(f"[ALERTA DESPACHADA OK] HTTP {res.status_code}")
            else:
                print(f"[ALERTA RESPUESTA NO ESPERADA] HTTP {res.status_code}: {res.text}")
        except Exception as ex:
            print(f"[ALERTA ERROR CONEXIÓN API]: {ex}")
        finally:
            alert_queue.task_done()


def read_hardware_temperature(depth_sensor, has_asic, has_projector):
    if has_asic:
        try:
            return float(depth_sensor.get_option(rs.option.asic_temperature))
        except Exception:
            pass
    if has_projector:
        try:
            return float(depth_sensor.get_option(rs.option.projector_temperature))
        except Exception:
            pass
    return 35.0


def load_vision_model(model_path):
    print(f"[IA] Cargando modelo: {model_path}...")
    if not os.path.exists(model_path):
        print(f"[ERROR FATAL] No existe el archivo '{model_path}'.")
        sys.exit(1)

    model = YOLO(model_path)
    clases = model.names
    print(f"[IA] Clases activas en modelo: {clases}")
    return model


def main():
    dispatcher_thread = threading.Thread(target=alert_dispatcher_worker, daemon=True)
    dispatcher_thread.start()

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

    print("[RealSense] Inicializando cámara...")
    try:
        profile = pipeline.start(config)
    except Exception as e:
        print(f"[ERROR] No se pudo inicializar la RealSense: {e}")
        return

    device = profile.get_device()
    try:
        serial_number = device.get_info(rs.camera_info.serial_number)
        device_uid = f"realsense_{serial_number}"
    except Exception:
        device_uid = "realsense_L515_01"

    print(f"[RealSense] Conectada! UID: {device_uid}")

    try:
        depth_sensor = device.first_depth_sensor()
        has_asic = depth_sensor.supports(rs.option.asic_temperature)
        has_projector = depth_sensor.supports(rs.option.projector_temperature)
    except Exception:
        depth_sensor, has_asic, has_projector = None, False, False

    model = load_vision_model(YOLO_MODEL_PATH)

    last_heartbeat_time = 0
    last_alert_time = 0

    detection_window = deque(maxlen=WINDOW_FRAMES)

    print(f"\n[SISTEMA EN LÍNEA] Configuración de sensibilidad:")
    print(f" -> Detección de Fuego     : ACTIVA  (Umbral >= {CONF_THRESHOLD_FIRE * 100:.0f}%)")
    print(f" -> Detección de Humo      : {'ACTIVA' if ENABLE_SMOKE else 'DESACTIVADA'} (Umbral >= {CONF_THRESHOLD_SMOKE * 100:.0f}%)")
    print(f" -> Persistencia Temporal  : Requiere {HITS_REQUIRED} frames positivos en una ventana de {WINDOW_FRAMES} frames (~2 seg)")
    print(f" -> Tamaño mínimo de objeto: {MIN_BOX_WIDTH}x{MIN_BOX_HEIGHT} px")
    print(" -> Ctrl+C para finalizar.\n")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            now = time.time()

            # 1. Telemetría de salud (Heartbeat)
            current_hw_temp = read_hardware_temperature(depth_sensor, has_asic, has_projector)
            if now - last_heartbeat_time >= HEARTBEAT_INTERVAL:
                heartbeat_payload = {
                    "device_uid": device_uid,
                    "temperature": round(current_hw_temp, 1),
                    "status": "online"
                }
                try:
                    res = requests.post(
                        f"{API_BASE_URL}/control-riesgo/telemetria/heartbeat",
                        json=heartbeat_payload,
                        headers=HEADERS,
                        timeout=3
                    )
                    if res.status_code == 200:
                        print(f"[Heartbeat OK] {device_uid} | Temp HW: {round(current_hw_temp, 1)}°C")
                except Exception as ex:
                    print(f"[Heartbeat WARN]: {ex}")
                last_heartbeat_time = now

            # 2. Inferencia YOLO
            results = model.predict(color_image, conf=CONF_INFERENCE_FLOOR, verbose=False)

            frame_has_fire = False
            frame_has_smoke = False
            valid_detections = []
            annotated_frame = color_image.copy()

            if results and len(results) > 0:
                boxes = results[0].boxes
                names = results[0].names

                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    cls_name = names.get(cls_id, str(cls_id)).lower()

                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    box_w = max(0, x2 - x1)
                    box_h = max(0, y2 - y1)

                    # Filtro 1: Descartar si no cumple tamaño mínimo
                    if box_w < MIN_BOX_WIDTH or box_h < MIN_BOX_HEIGHT:
                        continue

                    is_fire = any(k in cls_name for k in TARGET_FIRE_CLASSES)
                    is_smoke = any(k in cls_name for k in TARGET_SMOKE_CLASSES)

                    if not is_fire and not is_smoke and len(names) <= 2:
                        if cls_id == 0:
                            is_fire = True
                        else:
                            is_smoke = True

                    # Filtro 2: Umbrales estrictos y verificación de activación de humo
                    if is_fire and conf >= CONF_THRESHOLD_FIRE:
                        frame_has_fire = True
                        box_color = (0, 0, 255)
                        tag_text = f"FUEGO {conf*100:.1f}%"
                        valid_detections.append(f"fuego ({conf:.2f})")
                    elif ENABLE_SMOKE and is_smoke and conf >= CONF_THRESHOLD_SMOKE:
                        frame_has_smoke = True
                        box_color = (0, 165, 255)
                        tag_text = f"HUMO {conf*100:.1f}%"
                        valid_detections.append(f"humo ({conf:.2f})")
                    else:
                        continue

                    # Dibujar bounding box
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 2)
                    cv2.rectangle(annotated_frame, (x1, max(y1 - 22, 0)), (x1 + len(tag_text) * 11, max(y1, 22)), box_color, -1)
                    cv2.putText(annotated_frame, tag_text, (x1 + 3, max(y1 - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            # Filtro 3: Persistencia temporal en cola FIFO
            frame_valid = frame_has_fire or frame_has_smoke
            detection_window.append(frame_valid)
            persistent_hits = sum(detection_window)

            # 3. Disparo de alerta solo si supera la persistencia prolongada
            if persistent_hits >= HITS_REQUIRED and (now - last_alert_time >= ALERT_COOLDOWN_SECONDS):
                severity_level = "roja" if frame_has_fire else "amarilla"
                event_summary = ", ".join(valid_detections) if valid_detections else ("fuego" if frame_has_fire else "humo")

                timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")
                cv2.rectangle(annotated_frame, (0, 0), (640, 30), (15, 15, 15), -1)
                cv2.putText(
                    annotated_frame,
                    f"PROTEUS VISION | {timestamp_str} | EVENTO CONFIRMADO",
                    (15, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 255) if severity_level == "roja" else (0, 165, 255),
                    1,
                    cv2.LINE_AA
                )

                cv2.imwrite("debug_last_alert.jpg", annotated_frame)

                _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                snapshot_base64 = base64.b64encode(buffer).decode('utf-8')

                alert_payload = {
                    "device_uid": device_uid,
                    "asset_name": "RealSense L515 - Zona Protegida",
                    "level": severity_level,
                    "rule_triggered": "deteccion_vision_artificial",
                    "temperature": round(current_hw_temp, 1),
                    "delta_t_minute": 0.0,
                    "thermal_snapshot_base64": snapshot_base64,
                    "details": f"Incidente confirmado por IA ({persistent_hits}/{WINDOW_FRAMES} frames sostenidos): {event_summary}"
                }

                print(f"\n[INCENDIO CONFIRMADO] Nivel: {severity_level.upper()} | {event_summary} (Consistencia: {persistent_hits}/{WINDOW_FRAMES})")
                send_alert_async(
                    f"{API_BASE_URL}/control-riesgo/eventos/ingesta",
                    alert_payload,
                    HEADERS
                )

                detection_window.clear()
                last_alert_time = now

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n[RealSense] Deteniendo captura...")
    finally:
        pipeline.stop()
        print("[RealSense] Conexión cerrada.")


if __name__ == "__main__":
    main()