"""종합판 시험 공통 설정. synth.py는 현재 폴더를 프로젝트 루트로 보므로 루트로 옮긴 뒤 src를 경로에 넣는다."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "final_synthesis/src"))
