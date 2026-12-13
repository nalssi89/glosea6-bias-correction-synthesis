"""최종 설정(config/final_method.yaml)으로 한 발행분의 산출물을 만든다. 계산과 검사는 product.py에 있다.

사용 (프로젝트 루트에서):  python final_synthesis/src/05_final_product.py [YYYYMMDD] [--weights 가중표] [--out 폴더]
입력   final_synthesis/work/members/<set>/<init>/  (01_run_models.py 산출), results/mix_weights.csv (03_analyze.py 산출)
출력   final_synthesis/output/<init>/final_<var>_<scale>_<init>.nc, area_summary.csv, run_manifest.json

- 보정 멤버는 세 구현의 산출을 원 멤버 번호로 맞춰 같은지 확인한 뒤 그대로 쓴다 (차이의 최댓값을 속성에 적는다).
- 삼분위 확률은 멤버 비율이다. 강수 주별만 평년 확률과 섞는다: p = (1 - w) p_멤버 + w p_평년.
- 영역 요약(전체·남한·북한)은 멤버별 영역평균을 먼저 구해 계산한다. 격자 확률의 평균은 grid_prob_* 열에 따로 적는다.
- 혼합 가중이 없거나 겹치거나 0~1을 벗어나면, 또는 발행 전 검사를 통과하지 못하면 발행 폴더를 바꾸지 않고 종료 코드 1로 끝난다.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from product import IssueError, issue  # noqa: E402
from synth import FS  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="최종 설정의 발행분 산출물을 만든다")
    ap.add_argument("init", nargs="?", help="발행일 YYYYMMDD (월요일). 생략하면 work/members에 있는 가장 최근 발행분")
    ap.add_argument("--weights", help="혼합 가중 표 (기본 results/mix_weights.csv)")
    ap.add_argument("--out", help="발행 폴더의 상위 폴더 (기본 final_synthesis/output)")
    a = ap.parse_args(argv)
    try:
        init = a.init
        if init is None:
            found = sorted(p.name for p in (FS / "work/members/gpt_m1").glob("*") if p.name.isdigit())
            if not found: raise IssueError("work/members/gpt_m1에 발행분이 없다. 01_run_models.py를 먼저 실행한다")
            init = found[-1]
        issue(init, a.weights, a.out)
    except IssueError as e:
        print(f"발행 중단: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
