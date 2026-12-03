"""One-click auto-updater: finds latest sepa_github_deploy_*.zip in Downloads, extracts safely, commits & pushes to GitHub."""

import glob
import os
import subprocess
import sys
import zipfile

PROTECTED_NAMES = {".env", "toss_keys.json", "ohlcv_cache.pkl", "sepa_server.log"}


def main():
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(repo_dir)
    home_dir = os.path.expanduser("~")
    search_dirs = list(dict.fromkeys([
        parent_dir,
        repo_dir,
        r"C:\github",
        os.path.join(home_dir, "Downloads"),
        os.path.join(home_dir, "OneDrive", "Downloads"),
        os.path.join(home_dir, "Desktop"),
        os.path.join(home_dir, "OneDrive", "Desktop"),
    ]))
    candidates = []
    for d in search_dirs:
        if os.path.isdir(d):
            candidates.extend(glob.glob(os.path.join(d, "sepa_github_deploy_*.zip")))

    if not candidates:
        print("[안내] 아래 폴더들에서 sepa_github_deploy_*.zip 파일을 찾지 못했습니다:")
        for d in search_dirs:
            print(f"       - {d}")
        print("채팅에서 최신 ZIP 파일을 먼저 다운로드한 뒤 다시 실행해 주세요.")
        return

    latest_zip = max(candidates, key=os.path.getmtime)
    zip_name = os.path.basename(latest_zip)
    print(f"[1/3] 최신 배포 파일 발견: {zip_name}")
    print(f"      적용 폴더: {repo_dir}")

    extracted_cnt = 0
    with zipfile.ZipFile(latest_zip, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename.replace("\\", "/").lstrip("/")
            if not rel or rel.startswith(".git/") or os.path.basename(rel) in PROTECTED_NAMES:
                continue
            target = os.path.normpath(os.path.join(repo_dir, rel))
            if not target.startswith(repo_dir):
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                dst.write(src.read())
            extracted_cnt += 1

    print(f"[2/3] 압축 해제 및 덮어쓰기 완료 ({extracted_cnt}개 파일 · .env 안전 보존)")

    print("[3/3] GitHub 커밋 및 푸시 진행 중...")
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True)
    diff_res = subprocess.run(["git", "diff", "--staged", "--quiet"], cwd=repo_dir)
    if diff_res.returncode == 0:
        print("[완료] 변경된 파일이 없어 이미 최신 상태입니다!")
        return

    msg = f"chore: update SEPA dashboard ({zip_name})"
    subprocess.run(["git", "commit", "-m", msg], cwd=repo_dir, check=True)
    subprocess.run(["git", "pull", "--rebase", "origin", "main"], cwd=repo_dir, check=False)
    push_res = subprocess.run(["git", "push", "origin", "main"], cwd=repo_dir)
    if push_res.returncode == 0:
        print("\n[성공] GitHub 푸시 완료! 1~2분 뒤 아이폰 웹앱에서도 자동 반영됩니다.")
    else:
        print("\n[주의] git push 중 오류가 발생했습니다. GitHub Desktop에서 Push origin을 눌러주세요.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[오류] {exc}")
