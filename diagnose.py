"""Check the classroom Python and personal Git workspace without sending data."""

import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryFile


def main():
    root = Path(__file__).resolve().parent
    issues = []

    def check(ok, label, action):
        if ok:
            print("OK", label)
        else:
            issues.append(label)
            print("CHECK", label, "-", action)

    check(
        sys.version_info[:2] == (3, 11),
        "Python " + sys.version.split()[0],
        "수업용 Python 3.11을 선택하세요.",
    )
    check(
        Path(sys.prefix).resolve() == (root.parent / ".venv").resolve(),
        ".venv",
        "work 옆 .venv의 Python으로 다시 실행하세요.",
    )
    for package in (
        "numpy",
        "pandas",
        "matplotlib",
        "pillow",
        "ipykernel",
        "torch",
        "torchvision",
    ):
        try:
            print("설치", package, version(package))
        except PackageNotFoundError:
            check(False, package, "환경 선택 후에도 없으면 강사에게 알려 주세요.")

    try:
        with TemporaryFile(dir=root) as stream:
            stream.write(b"work")
            stream.seek(0)
            check(stream.read() == b"work", "파일 저장", "개인 폴더를 확인하세요.")
    except OSError:
        check(False, "파일 저장", "쓰기 권한과 여유 공간을 확인하세요.")

    check(shutil.which("uv"), "uv", "설치 후 터미널을 다시 여세요.")
    if shutil.which("git"):

        def git(*args):
            return subprocess.run(
                ["git", *args],
                cwd=root,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout.strip()

        top = git("rev-parse", "--show-toplevel")
        personal = bool(top) and Path(top).resolve() == root
        check(
            personal, "개인 Git 루트", "work 자체를 복제하거나 오프라인 초기화하세요."
        )
        if personal:
            for field in ("user.name", "user.email"):
                check(
                    git("config", "--local", "--get", field),
                    field,
                    "본인 작성자 정보를 이 저장소에 설정하세요.",
                )
            print(
                "origin 있음: 본인 주소인지 확인하세요."
                if "origin" in git("remote").splitlines()
                else "origin 없음: 커밋 후 bundle로 백업하세요."
            )
    else:
        check(False, "Git", "Git 설치 후 터미널을 다시 여세요.")
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())
