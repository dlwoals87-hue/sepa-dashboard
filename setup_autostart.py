"""Cross-version Windows Startup installer/uninstaller for SEPA V2.0 background server."""

import os
import socket
import subprocess
import sys
import time


def get_startup_vbs_path() -> str:
    appdata = os.environ.get("APPDATA") or os.path.expanduser("~")
    return os.path.join(
        appdata,
        "Microsoft",
        "Windows",
        "Start Menu",
        "Programs",
        "Startup",
        "SEPA_Dashboard_Background.vbs",
    )


def install():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    exe = sys.executable

    vbs_path = get_startup_vbs_path()
    os.makedirs(os.path.dirname(vbs_path), exist_ok=True)
    vbs_content = (
        'Set shell = CreateObject("WScript.Shell")\r\n'
        f'shell.CurrentDirectory = "{base_dir}"\r\n'
        f'shell.Run """{exe}"" start_dashboard.py --bg", 0, False\r\n'
    )
    with open(vbs_path, "w", encoding="utf-8") as f:
        f.write(vbs_content)

    subprocess.Popen(["wscript.exe", vbs_path], cwd=base_dir)
    print("백그라운드 서버 시작 대기 중 (최대 10초)...")
    ok = False
    for _ in range(20):
        time.sleep(0.5)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", 8765)) == 0:
                ok = True
                break

    print("")
    if ok:
        print("[성공] Windows 시작프로그램에 등록되었고, 백그라운드 서버가 8765 포트에서 실행 중입니다!")
        print("이제 검은 창 없이 브라우저에서 아래 주소를 열어 쓰시면 됩니다:")
        print("http://127.0.0.1:8765/investment_dashboard_v2.html")
    else:
        print("[확인 필요] 시작프로그램 등록은 완료되었으나 8765 포트가 아직 응답하지 않습니다.")
        log_p = os.path.join(base_dir, "sepa_server.log")
        if os.path.exists(log_p):
            print("--- sepa_server.log ---")
            with open(log_p, "r", encoding="utf-8", errors="replace") as lf:
                print("".join(lf.readlines()[-10:]))
    print("")


def uninstall():
    vbs_path = get_startup_vbs_path()
    print("")
    if os.path.exists(vbs_path):
        os.remove(vbs_path)
        print("[완료] Windows 시작프로그램 자동 실행이 해제되었습니다.")
    else:
        print("등록된 자동 실행 파일이 없습니다.")
    print("")


if __name__ == "__main__":
    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else "install"
    if cmd == "uninstall":
        uninstall()
    else:
        install()
