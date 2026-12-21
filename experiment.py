"""Save only explicitly selected experiment evidence in the personal repository."""

import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

# IPython restores __file__ after %run finishes.
ROOT = Path(__file__).resolve().parent
CRITERIA = {
    3: "r02 장치 비교 조건 통제",
    6: "r08 예측·관측·오차 연결",
    13: "r09 피드백 전후 판단 변화와 다음 실험",
}


def record(day, *, condition, metrics, interpretation):
    """Record numeric observations, not raw inputs, console logs or credentials."""
    if type(day) is not int or not 1 <= day <= 15:
        raise ValueError("일차는 1~15 정수입니다.")
    if not all(isinstance(s, str) and s.strip() for s in (condition, interpretation)):
        raise ValueError("실행 조건과 판단을 적어 주세요.")
    if (
        not isinstance(metrics, dict)
        or not metrics
        or not all(
            isinstance(k, str) and k.strip() and type(v) in (int, float)
            for k, v in metrics.items()
        )
    ):
        raise ValueError("지표명과 숫자를 짝지어 주세요. 배열은 요약값만 사용하세요.")
    root = ROOT
    base = None
    dirty = None
    if (root / ".git").exists() and shutil.which("git"):
        head = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=root, capture_output=True, check=False,
        )
        if head.returncode == 0:
            base = head.stdout.decode("ascii").strip()
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root, capture_output=True, check=False,
            )
            if status.returncode == 0:
                dirty = bool(status.stdout)
    now = datetime.now(UTC)
    entry = {
        "day": day,
        "criterion": CRITERIA.get(day),
        "utc": now.isoformat(),
        "python": sys.version.split()[0],
        "base_commit": base,
        "dirty_before_save": dirty,
        "condition": condition,
        "metrics": metrics,
        "interpretation": interpretation,
    }
    data = json.dumps(entry, indent=2, ensure_ascii=False, allow_nan=False)
    path = Path("experiments") / f"day{day:02}-{now:%Y%m%dT%H%M%S%fZ}.json"
    with (root / path).open("x", encoding="utf-8") as file:
        file.write(data + "\n")
    return path.as_posix()
