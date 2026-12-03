import sys
import threading
import time
import pyrealsense2 as rs
import numpy as np
import cv2
from flask import Flask, Response, jsonify

app = Flask(__name__)

# --- CONFIGURACIÓN ---
MIN_OBJECT_HEIGHT_CM = 2.0   # Altura mínima sobre la mesa para considerarlo un paquete (en cm)
MAX_DISTANCE_M = 2.0         # Distancia máxima de lectura de la cámara (en metros)
MIN_AREA_PX = 4000           # Área mínima en píxeles para filtrar ruido

# Configurar pipeline de Intel RealSense
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

profile = pipeline.start(config)
align = rs.align(rs.stream.color)

# Obtener parámetros intrínsecos de la lente para convertir píxeles -> metros 3D
depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()
intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()

# Sincronización y almacenamiento de estado
frame_lock = threading.Lock()
latest_color_image = None
latest_depth_image = None

last_measurement_lock = threading.Lock()
last_measurement = []

def pixel_to_3d(x, y, depth_m):
    """Convierte un píxel (x, y) con profundidad real a coordenadas métricas 3D (X, Y, Z)."""
    return np.array(rs.rs2_deproject_pixel_to_point(intrinsics, [float(x), float(y)], float(depth_m)))

def camera_worker():
    """Hilo continuo de adquisición de frames desde RealSense."""
    global latest_color_image, latest_depth_image
    while True:
        try:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if not depth_frame or not color_frame:
                continue

            color_img = np.asanyarray(color_frame.get_data())
            depth_img = np.asanyarray(depth_frame.get_data()) * depth_scale

            with frame_lock:
                latest_color_image = color_img
                latest_depth_image = depth_img
        except Exception:
            time.sleep(0.01)

def medir_paquete_actual():
    """Procesa el último frame disponible y calcula las dimensiones 3D del paquete."""
    global last_measurement
    with frame_lock:
        if latest_color_image is None or latest_depth_image is None:
            print("[AVISO] La cámara aún no ha capturado frames.")
            return
        depth_image = latest_depth_image.copy()

    # 1. Estimar la distancia del plano base (mesa)
    valid_depths = depth_image[(depth_image > 0.2) & (depth_image < MAX_DISTANCE_M)]
    if len(valid_depths) == 0:
        print("[AVISO] No se obtuvieron lecturas de profundidad válidas.")
        return

    table_distance_m = np.percentile(valid_depths, 85)

    # 2. Crear máscara de objetos que sobresalen de la mesa
    height_map_cm = (table_distance_m - depth_image) * 100.0
    mask = np.where((height_map_cm > MIN_OBJECT_HEIGHT_CM) & (depth_image > 0.2), 255, 0).astype(np.uint8)

    # Limpiar ruido morfológico
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected_items = []

    for cnt in contours:
        if cv2.contourArea(cnt) < MIN_AREA_PX:
            continue

        rect = cv2.minAreaRect(cnt)
        box = np.int32(cv2.boxPoints(rect))

        obj_mask = np.zeros(depth_image.shape, dtype=np.uint8)
        cv2.drawContours(obj_mask, [cnt], -1, 255, -1)
        obj_depths = depth_image[(obj_mask == 255) & (depth_image > 0.2)]

        if len(obj_depths) > 0:
            top_distance_m = np.median(obj_depths)
            height_cm = (table_distance_m - top_distance_m) * 100.0

            pts_3d = [pixel_to_3d(pt[0], pt[1], top_distance_m) for pt in box]
            side_1_cm = np.linalg.norm(pts_3d[0] - pts_3d[1]) * 100.0
            side_2_cm = np.linalg.norm(pts_3d[1] - pts_3d[2]) * 100.0

            largo_cm = max(side_1_cm, side_2_cm)
            ancho_cm = min(side_1_cm, side_2_cm)

            cx, cy = int(rect[0][0]), int(rect[0][1])
            label = f"{largo_cm:.1f} x {ancho_cm:.1f} x {height_cm:.1f} cm"

            detected_items.append({
                "box": box,
                "label": label,
                "center": (cx, cy)
            })

            print(f"\n=======================================================")
            print(f"[MEDICIÓN 3D] Largo: {largo_cm:.1f} cm | Ancho: {ancho_cm:.1f} cm | Alto: {height_cm:.1f} cm")
            print(f"=======================================================\n")

    if not detected_items:
        print("\n[AVISO] No se detectó ningún paquete que cumpla con los requisitos mínimos.\n")

    with last_measurement_lock:
        last_measurement = detected_items

def console_listener():
    """Escucha la tecla ENTER en la consola para ordenar el escaneo."""
    time.sleep(1.0)
    print("\n" + "=" * 55)
    print(" SISTEMA DE MEDICIÓN 3D REAL-SENSE LISTO")
    print(" Presione [ENTER] en esta terminal para medir el paquete.")
    print("=" * 55 + "\n")
    while True:
        try:
            sys.stdin.readline()
            print("[ESCANEANDO...] Procesando paquete...")
            medir_paquete_actual()
            print("Listo. Presione [ENTER] para realizar otra medición...")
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

        if boxes_to_draw:
            for item in boxes_to_draw:
                cv2.drawContours(output, [item["box"]], 0, (0, 255, 0), 2)
                cx, cy = item["center"]
                cv2.putText(output, item["label"], (max(10, cx - 110), max(30, cy)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        else:
            cv2.putText(output, "Presione [ENTER] en consola para medir", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        _, buffer = cv2.imencode('.jpg', output)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)

@app.route('/')
def index():
    return '''<html>
<body style="background:#111;color:#fff;font-family:sans-serif;text-align:center;">
    <h3>Intel RealSense - Medicion 3D</h3>
    <p>Presione <b>[ENTER]</b> en la terminal o presione el botón:</p>
    <button onclick="fetch('/scan', {method:'POST'})" style="padding:10px 22px;font-size:16px;background:#28a745;color:#fff;border:none;border-radius:4px;cursor:pointer;margin-bottom:12px;">Escanear / Medir Paquete [ENTER]</button><br/>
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