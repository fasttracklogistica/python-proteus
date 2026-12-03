#!/usr/bin/env python3
"""
Simulador interactivo de telemetría y alertas para el Sistema de Prevención de Incendios (Proteus).
Permite inyectar eventos reales en el backend para validar el refresco en vivo del Dashboard,
la tabla histórica de alertas y la matriz de dispositivos.
"""

import os
import sys
import time
import base64
from datetime import datetime
import requests
import numpy as np
import cv2

# ============================================================
# CONFIGURACIÓN DE CONEXIÓN
# ============================================================
API_BASE_URL = os.getenv("PROTEUS_API_URL", "http://localhost/proteus/public/api")
API_TOKEN = os.getenv("PROTEUS_API_TOKEN", "stLH7U7PkIOPyNV6BXPN9XQvwVIw9E6jNQ6y3tTX0GFWYzXFtgHLxlnhLkl4")

HEADERS = {
    "Authorization": f"Bearer {API_TOKEN}",
    "Accept": "application/json",
    "Content-Type": "application/json",
}

DEVICES_PRESET = [
    {"uid": "realsense_L515_01", "name": "Intel RealSense L515 (Óptica IA)", "zone": "Docks Carga Norte"},
    {"uid": "HEATPRO_TGBT_01", "name": "Hikvision HeatPro (Sala TGBT)", "zone": "Sala Principal TGBT"},
    {"uid": "HEATPRO_BAT_02", "name": "Hikvision HeatPro (Baterías)", "zone": "Sector Autoelevadores"},
    {"uid": "HEATPRO_PAS_03", "name": "Hikvision HeatPro (Pasillo 4)", "zone": "Depósito Racks Aislados"},
]


def generar_snapshot_sintetico(titulo: str, nivel: str, temp_c: float, tag_deteccion: str = None) -> str:
    """Genera una imagen simulada (640x480) con retícula, timestamp y recuadros delimitadores."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)

    # Fondo degradado simulando visión nocturna / infrarroja
    for y in range(480):
        img[y, :, :] = (int(25 + 20 * (y / 480)), int(20 + 10 * (y / 480)), int(20 + 10 * (y / 480)))

    # Cuadrícula técnica de referencia
    for x in range(0, 640, 64):
        cv2.line(img, (x, 0), (x, 480), (45, 45, 45), 1)
    for y in range(0, 480, 48):
        cv2.line(img, (0, y), (640, y), (45, 45, 45), 1)

    color_box = (0, 0, 255) if nivel == "roja" else (0, 165, 255)

    # Bounding Box simulado del conato/punto caliente
    x1, y1, x2, y2 = 180, 140, 450, 340
    cv2.rectangle(img, (x1, y1), (x2, y2), color_box, 2)
    cv2.drawMarker(img, (int((x1 + x2) / 2), int((y1 + y2) / 2)), color_box, cv2.MARKER_CROSS, 24, 2)

    # Etiqueta de detección IA
    texto_tag = tag_deteccion if tag_deteccion else f"FOCO TERMICO {temp_c:.1f} °C"
    cv2.rectangle(img, (x1, y1 - 25), (x1 + len(texto_tag) * 11 + 10, y1), color_box, -1)
    cv2.putText(img, texto_tag, (x1 + 6, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    # Barra superior de OSD (On-Screen Display)
    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(img, f"PROTEUS EDGE AI | {titulo.upper()}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"FECHA/HORA: {ts_str} | T_MAX: {temp_c:.1f}C", (15, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    # Barra inferior
    cv2.rectangle(img, (0, 450), (640, 480), (15, 15, 15), -1)
    cv2.putText(img, f"STATUS: ALERTA {nivel.upper()} | SIMULADOR CONTROL RIESGO", (15, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color_box, 1, cv2.LINE_AA)

    _, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buffer).decode("utf-8")


def post_evento(payload: dict):
    """Envía la alerta al endpoint de ingesta de Laravel."""
    url = f"{API_BASE_URL}/control-riesgo/eventos/ingesta"
    try:
        print(f"\n[POST] Enviando evento a {url}...")
        res = requests.post(url, json=payload, headers=HEADERS, timeout=6)
        if res.status_code in (200, 201):
            data = res.json()
            print(f" -> [OK {res.status_code}] Evento registrado con ID #{data.get('event_id')}: {data.get('message')}")
        else:
            print(f" -> [ERROR {res.status_code}]: {res.text}")
    except Exception as e:
        print(f" -> [ERROR CONEXIÓN]: {e}")


def post_heartbeat(device_uid: str, temperature: float, status: str = "online"):
    """Envía un pulso de telemetría / heartbeat al endpoint correspondiente."""
    url = f"{API_BASE_URL}/control-riesgo/telemetria/heartbeat"
    payload = {
        "device_uid": device_uid,
        "temperature": temperature,
        "status": status
    }
    try:
        res = requests.post(url, json=payload, headers=HEADERS, timeout=4)
        if res.status_code == 200:
            print(f" -> [Heartbeat OK] {device_uid} ({temperature} °C)")
        else:
            print(f" -> [Heartbeat WARN {res.status_code}]: {res.text}")
    except Exception as e:
        print(f" -> [ERROR Heartbeat]: {e}")


def menu_principal():
    while True:
        print("\n" + "=" * 65)
        print("  SIMULADOR DE EVENTOS DE PREVENCIÓN DE INCENDIOS (PROTEUS)")
        print("  Endpoint destino:", API_BASE_URL)
        print("=" * 65)
        print(" [1] ROJA: Visión Artificial / Llama viva (RealSense L515)")
        print(" [2] AMARILLA: Visión Artificial / Detección de Humo (RealSense L515)")
        print(" [3] ROJA: Umbral Absoluto Crítico (>70°C) en Tablero TGBT")
        print(" [4] AMARILLA: Umbral Absoluto Advertencia (>55°C) en Sala Baterías")
        print(" [5] ROJA: Gradiente de Subida Rápida (dT/dt = +7.2 °C/min)")
        print(" [6] AMARILLA: Diferencial entre Fases Eléctricas (Delta Fase > 9.5°C)")
        print(" [7] ROJA: Correlación Multivariable (Carga + Sobrecalentamiento)")
        print(" [8] TELEMETRÍA: Enviar Heartbeat Normal a todas las cámaras (Online)")
        print(" [9] TELEMETRÍA: Simular Advertencia por Temperatura de Hardware (48°C)")
        print(" [10] RÁFAGA: Disparar emergencia múltiple coordinada (3 alertas)")
        print(" [0] Salir")
        print("-" * 65)

        opcion = input("Selecciona una opción [0-10]: ").strip()

        if opcion == "1":
            # Visión Artificial: Fuego Confirmado
            dev = DEVICES_PRESET[0]
            temp = 38.5
            b64 = generar_snapshot_sintetico("Docks - L515 Vision", "roja", temp, "FUEGO CONFIRMADO 94.8%")
            payload = {
                "device_uid": dev["uid"],
                "asset_name": "Docks de Carga - Sector Descarga A1",
                "level": "roja",
                "rule_triggered": "deteccion_vision_artificial",
                "temperature": temp,
                "delta_t_minute": 0.0,
                "thermal_snapshot_base64": b64,
                "details": "Conato de llama viva detectado por IA óptica en pallet de embalajes.",
            }
            post_evento(payload)

        elif opcion == "2":
            # Visión Artificial: Humo
            dev = DEVICES_PRESET[0]
            temp = 34.0
            b64 = generar_snapshot_sintetico("Docks - L515 Vision", "amarilla", temp, "HUMO DETECTADO 78.2%")
            payload = {
                "device_uid": dev["uid"],
                "asset_name": "Docks de Carga - Portón 4",
                "level": "amarilla",
                "rule_triggered": "deteccion_vision_artificial",
                "temperature": temp,
                "delta_t_minute": 0.0,
                "thermal_snapshot_base64": b64,
                "details": "Columna de humo blanco incipiente detectada por modelo YOLOv8.",
            }
            post_evento(payload)

        elif opcion == "3":
            # Umbral Absoluto Crítico TGBT
            dev = DEVICES_PRESET[1]
            temp = 78.4
            b64 = generar_snapshot_sintetico("TGBT - Termografía", "roja", temp, "TEMP MAX: 78.4 C")
            payload = {
                "device_uid": dev["uid"],
                "asset_name": "Tablero General TGBT - Interruptor Principal",
                "level": "roja",
                "rule_triggered": "umbral_absoluto",
                "temperature": temp,
                "delta_t_minute": 3.8,
                "thermal_snapshot_base64": b64,
                "details": "Punto caliente severo supera umbral crítico de 70.0 °C en barra de cobre.",
            }
            post_evento(payload)

        elif opcion == "4":
            # Umbral Absoluto Advertencia Baterías
            dev = DEVICES_PRESET[2]
            temp = 58.2
            b64 = generar_snapshot_sintetico("Baterías - Termografía", "amarilla", temp, "TEMP MAX: 58.2 C")
            payload = {
                "device_uid": dev["uid"],
                "asset_name": "Cargador Rápido Autoelevador #03",
                "level": "amarilla",
                "rule_triggered": "umbral_absoluto",
                "temperature": temp,
                "delta_t_minute": 1.2,
                "thermal_snapshot_base64": b64,
                "details": "Celda de litio en proceso de carga supera umbral de advertencia (55.0 °C).",
            }
            post_evento(payload)

        elif opcion == "5":
            # Gradiente Térmico Acelerado
            dev = DEVICES_PRESET[3]
            temp = 63.5
            b64 = generar_snapshot_sintetico("Racks - Gradiente Térmico", "roja", temp, "dT/dt: +7.2 C/min")
            payload = {
                "device_uid": dev["uid"],
                "asset_name": "Rack de Almacenamiento Sector C - Nivel 3",
                "level": "roja",
                "rule_triggered": "gradiente_subida",
                "temperature": temp,
                "delta_t_minute": 7.2,
                "thermal_snapshot_base64": b64,
                "details": "Gradiente térmico acelerado detectado: subida anómala de +7.2 °C/min (límite: 5.0 °C/min).",
            }
            post_evento(payload)

        elif opcion == "6":
            # Diferencial entre fases eléctricas
            dev = DEVICES_PRESET[1]
            temp = 61.0
            b64 = generar_snapshot_sintetico("TGBT - Fase R vs S", "amarilla", temp, "DELTA FASE: 9.8 C")
            payload = {
                "device_uid": dev["uid"],
                "asset_name": "TGBT Secundario - Bornera Fase S",
                "level": "amarilla",
                "rule_triggered": "diferencial_pares",
                "temperature": temp,
                "delta_t_minute": 1.5,
                "thermal_snapshot_base64": b64,
                "details": "Desbalance térmico de fase simétrica: Fase S está 9.8 °C por encima de Fase R y T.",
            }
            post_evento(payload)

        elif opcion == "7":
            # Correlación Multivariable
            dev = DEVICES_PRESET[2]
            temp = 72.0
            b64 = generar_snapshot_sintetico("Baterías - Multivariable", "roja", temp, "MULTIVARIABLE CRITICO")
            payload = {
                "device_uid": dev["uid"],
                "asset_name": "Batería Tracción Gel #12",
                "level": "roja",
                "rule_triggered": "correlacion_multivariable",
                "temperature": temp,
                "delta_t_minute": 4.1,
                "thermal_snapshot_base64": b64,
                "details": "Correlación anómala: curva de corriente nominal con disparo desproporcionado de temperatura.",
            }
            post_evento(payload)

        elif opcion == "8":
            # Heartbeat normal para todos los equipos
            print("\n[TELEMETRÍA] Enviando heartbeats normales (31.0 - 36.5 °C)...")
            for d in DEVICES_PRESET:
                t = round(31.0 + np.random.uniform(0.5, 4.0), 1)
                post_heartbeat(d["uid"], t, "online")

        elif opcion == "9":
            # Heartbeat con advertencia de temperatura en hardware
            print("\n[TELEMETRÍA] Simulando sobrecalentamiento interno de hardware...")
            dev = DEVICES_PRESET[0]
            post_heartbeat(dev["uid"], 48.5, "warning")

        elif opcion == "10":
            # Ráfaga coordinada de emergencia
            print("\n[RÁFAGA] Inyectando 3 alertas simultáneas...")

            # 1. Alerta Llama en RealSense
            b64_1 = generar_snapshot_sintetico("Docks - Fuego", "roja", 42.0, "FUEGO 96%")
            post_evento({
                "device_uid": DEVICES_PRESET[0]["uid"],
                "asset_name": "Docks de Carga - Portón 1",
                "level": "roja",
                "rule_triggered": "deteccion_vision_artificial",
                "temperature": 42.0,
                "delta_t_minute": 0.0,
                "thermal_snapshot_base64": b64_1,
                "details": "Ráfaga de prueba: Detección óptica de fuego.",
            })
            time.sleep(0.5)

            # 2. Alerta TGBT Crítico
            b64_2 = generar_snapshot_sintetico("TGBT - Sobrecalentamiento", "roja", 82.5, "82.5 C")
            post_evento({
                "device_uid": DEVICES_PRESET[1]["uid"],
                "asset_name": "TGBT Barra Principal",
                "level": "roja",
                "rule_triggered": "umbral_absoluto",
                "temperature": 82.5,
                "delta_t_minute": 5.5,
                "thermal_snapshot_base64": b64_2,
                "details": "Ráfaga de prueba: Alarma térmica extrema en barras.",
            })
            time.sleep(0.5)

            # 3. Alerta Amarilla Humo
            b64_3 = generar_snapshot_sintetico("Racks - Humo", "amarilla", 32.0, "HUMO 81%")
            post_evento({
                "device_uid": DEVICES_PRESET[3]["uid"],
                "asset_name": "Pasillo Principal Racks",
                "level": "amarilla",
                "rule_triggered": "deteccion_vision_artificial",
                "temperature": 32.0,
                "delta_t_minute": 0.0,
                "thermal_snapshot_base64": b64_3,
                "details": "Ráfaga de prueba: Detección de humo difuso.",
            })

        elif opcion == "0":
            print("\nSaliendo del simulador.")
            sys.exit(0)
        else:
            print("\n[!] Opción no válida. Ingresa un número del 0 al 10.")


if __name__ == "__main__":
    try:
        menu_principal()
    except KeyboardInterrupt:
        print("\n\nSimulador interrumpido por el usuario.")
        sys.exit(0)
