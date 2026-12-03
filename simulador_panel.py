#!/usr/bin/env python3
import base64
import time
import requests
import numpy as np
import cv2

API_URL = "http://localhost/proteus/public/api/control-riesgo/eventos/ingesta"
API_TOKEN = "stLH7U7PkIOPyNV6BXPN9XQvwVIw9E6jNQ6y3tTX0GFWYzXFtgHLxlnhLkl4"
DEVICE_UID = "realsense_f1371935"

HEADERS = {
    "Authorization": f"Bearer {API_TOKEN}",
    "Accept": "application/json",
    "Content-Type": "application/json",
}

def generar_snapshot(tipo_evento, texto_alerta, color_bgr):
    """Genera una imagen simulada de la cámara con bounding box y telemetría."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Fondo con gradiente sutil simulando visión de sensor
    for y in range(480):
        img[y, :] = (int(20 + y * 0.05), int(15 + y * 0.03), int(25 + y * 0.04))
    
    # Encabezado
    cv2.putText(img, "PROTEUS SIMULATOR - ASSET MONITOR", (30, 45), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    cv2.putText(img, f"DEVICE: {DEVICE_UID}", (30, 75), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (130, 130, 130), 1)

    # Bounding Box simulado
    cv2.rectangle(img, (170, 130), (470, 370), color_bgr, 3)
    cv2.putText(img, texto_alerta, (175, 120), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_bgr, 2)

    # Marca de agua / Timestamp
    timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(img, f"TIMESTAMP: {timestamp_str}", (30, 445), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    _, buffer = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return base64.b64encode(buffer).decode('utf-8')

def despachar(payload):
    print(f"\n[ENVIANDO] -> Nivel: {payload['level'].upper()} | Regla: {payload['rule_triggered']}")
    try:
        res = requests.post(API_URL, json=payload, headers=HEADERS, timeout=5)
        if res.status_code in [200, 201]:
            print(f"[EXITO {res.status_code}] Alerta inyectada correctamente en Proteus.")
        else:
            print(f"[ERROR {res.status_code}] {res.text}")
    except requests.exceptions.RequestException as e:
        print(f"[FALLO DE CONEXION] No se pudo alcanzar la API: {e}")

def menu():
    while True:
        print("\n" + "="*55)
        print("     PANEL DE SIMULACION DE ALERTAS - PROTEUS")
        print("="*55)
        print(" [1] Alerta Roja    - Deteccion de Fuego (Llama directa)")
        print(" [2] Alerta Amarilla- Deteccion de Humo")
        print(" [3] Alerta Naranja - Gradiente Termico Critico (+5.2 C/min)")
        print(" [4] Alerta Roja    - Temperatura Absoluta Critica (88.5 C)")
        print(" [5] Alerta Verde   - Telemetria Normal (Sin anomalías)")
        print(" [q] Salir")
        print("="*55)
        
        opcion = input("Selecciona una opcion (1-5 o q): ").strip().lower()

        if opcion == '1':
            snap = generar_snapshot("fuego", "FIRE 96.4%", (0, 0, 255))
            despachar({
                "device_uid": DEVICE_UID,
                "asset_name": "Transformador Principal TR-01",
                "level": "roja",
                "rule_triggered": "deteccion_llama_directa",
                "temperature": 74.2,
                "delta_t_minute": 4.8,
                "thermal_snapshot_base64": snap,
                "details": "Simulacion de deteccion visual de llama abierta mediante IA."
            })

        elif opcion == '2':
            snap = generar_snapshot("humo", "SMOKE 88.1%", (0, 165, 255))
            despachar({
                "device_uid": DEVICE_UID,
                "asset_name": "Rack de Baterias UPS-B",
                "level": "amarilla",
                "rule_triggered": "deteccion_humo",
                "temperature": 39.5,
                "delta_t_minute": 1.1,
                "thermal_snapshot_base64": snap,
                "details": "Simulacion de presencia de columnas de humo denso."
            })

        elif opcion == '3':
            snap = generar_snapshot("gradiente", "dT/dt: +5.2 C/min", (0, 140, 255))
            despachar({
                "device_uid": DEVICE_UID,
                "asset_name": "Tablero Seccional TS-04",
                "level": "naranja",
                "rule_triggered": "aumento_anomalo_temperatura",
                "temperature": 62.0,
                "delta_t_minute": 5.2,
                "thermal_snapshot_base64": snap,
                "details": "Simulacion de aceleracion termica superior al umbral operativo."
            })

        elif opcion == '4':
            snap = generar_snapshot("sobretemperatura", "CRITICAL TEMP: 88.5 C", (0, 0, 255))
            despachar({
                "device_uid": DEVICE_UID,
                "asset_name": "Motor Extractor Nave 2",
                "level": "roja",
                "rule_triggered": "temperatura_maxima_superada",
                "temperature": 88.5,
                "delta_t_minute": 0.8,
                "thermal_snapshot_base64": snap,
                "details": "Simulacion de sobrecalentamiento sostenido por encima de 85 C."
            })

        elif opcion == '5':
            snap = generar_snapshot("normal", "NORMAL STATE", (0, 255, 0))
            despachar({
                "device_uid": DEVICE_UID,
                "asset_name": "Transformador Principal TR-01",
                "level": "verde",
                "rule_triggered": "condicion_normal",
                "temperature": 34.2,
                "delta_t_minute": 0.1,
                "thermal_snapshot_base64": snap,
                "details": "Reporte de estado de linea de base sin desviaciones."
            })

        elif opcion == 'q':
            print("\nSaliendo del simulador...")
            break
        else:
            print("\nOpcion no valida. Ingresa un numero del 1 al 5 o 'q'.")

if __name__ == "__main__":
    menu()
