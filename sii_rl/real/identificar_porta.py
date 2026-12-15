"""Passo 0: descobrir qual porta é o Follower e qual é o Leader (só leitura).

Uso:  python real/identificar_porta.py /dev/ttyACM0 /dev/ttyACM1
      (no Windows: python real/identificar_porta.py COM5 COM6)

Lê a tensão, a temperatura e o torque dos 6 motores em cada porta. O Follower tem a
fonte de 12 V (ou 7,4 V); o Leader costuma estar a 5 V. Não escreve nada nos motores.
"""
import sys

import so101_real as r


def probe(port):
  bus = r.RealBus(port)
  with bus:
    volts = bus.bus.sync_read("Present_Voltage", normalize=False, num_retry=3)
    temps = bus.bus.sync_read("Present_Temperature", normalize=False, num_retry=3)
    torque = bus.torque_states()
    pos = bus.raw()
  v = sum(volts.values()) / len(volts) / 10  # register unit is 0.1 V
  return v, temps, torque, pos


def main():
  ports = sys.argv[1:] or ["/dev/ttyACM0", "/dev/ttyACM1"]
  for port in ports:
    print(f"\n=== {port} ===")
    try:
      v, temps, torque, pos = probe(port)
    except Exception as error:  # noqa: BLE001
      print(f"  não consegui ler: {type(error).__name__}: {str(error).strip()[:200]}")
      continue
    role = "FOLLOWER (fonte > 6 V)" if v > 6 else "LEADER (≈5 V)"
    print(f"  tensão média {v:.1f} V  ->  provavelmente {role}")
    print(f"  torque: {torque}")
    print(f"  temperatura (°C): {temps}")
    print(f"  posição (ticks): {[round(p) for p in pos]}")


if __name__ == "__main__":
  main()
