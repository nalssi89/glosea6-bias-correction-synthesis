"""GitHub Pages용 정적 사이트(site/)를 만든다: 종합 문서, 검증 대시보드, 세부 문서.

사용 (프로젝트 루트에서):
    uv run --no-project --python 3.12 --with markdown==3.7 python final_synthesis/src/09_site.py
입력: REPORT.md, 문서 목록(DOCS)의 마크다운, final_synthesis/dashboard/index.html, 문서가 참조하는 그림
출력: site/index.html (종합 문서), site/dashboard/index.html (검증 대시보드), site/docs/*.html, site/<원래 경로>의 그림
문서 안의 상대 링크는 사이트 안 문서·그림이면 사이트 경로로, 그 밖의 파일이면 GitHub 저장소 링크로 바꾼다.
"""
import html
import os
import re
import shutil
from pathlib import Path

import markdown
from markdown.extensions.toc import slugify_unicode

ROOT = Path.cwd(); SITE = ROOT / "site"
REPO = "https://github.com/nalssi89/glosea6-bias-correction-synthesis"; BRANCH = "main"
DOCS = {  # 원본 경로: (사이트 경로, 메뉴 이름)
    "REPORT.md": ("index.html", "종합 문서"),
    "M1_REPORT.md": ("docs/m1_report.html", "M1 방법·검증 보고서"),
    "docs/bias_correction_rethink.md": ("docs/bias_correction_rethink.html", "편의보정 재검토"),
    "final_synthesis/README.md": ("docs/final_synthesis.html", "종합 검증 보고서"),
    "docs/implementation_plan.md": ("docs/implementation_plan.html", "구현계획서 v4.6"),
    "claude/reports/final_report.md": ("docs/claude_report.html", "Claude 구현 보고서"),
    "gemini/reports/bias_correction_report_ko.md": ("docs/gemini_report.html", "Gemini 구현 보고서"),
    "gpt/reports/gpt_implementation.md": ("docs/gpt_report.html", "GPT 구현 보고서"),
    "completion_audit/README.md": ("docs/completion_audit.html", "완결성 점검"),
    "ERA5_ASOS/README.md": ("docs/era5_asos.html", "관측 자료 설명"),
}
DASH_SRC = "final_synthesis/dashboard/index.html"; DASH_DST = "dashboard/index.html"
IMG = (".png", ".svg", ".jpg", ".jpeg", ".gif")

CSS = """
:root{--bg:#F3F5F8;--card:#fff;--ink:#14171B;--ink2:#5D6570;--line:rgba(20,23,27,.09);--grid:#E6E9ED;--accent:#0B8FD8;--raw:#8E5BB5}
*{box-sizing:border-box}html{scroll-padding-top:70px}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.7 -apple-system,BlinkMacSystemFont,"Pretendard","Apple SD Gothic Neo","Noto Sans KR","Segoe UI",sans-serif}
.top{position:sticky;top:0;z-index:5;background:rgba(255,255,255,.94);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.top .in{max-width:1320px;margin:0 auto;padding:10px 20px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
.top b{font-size:15px;margin-right:6px}.top a{font-size:13.5px;color:var(--ink);text-decoration:none;padding:5px 11px;border-radius:999px;border:1px solid var(--line);background:var(--card);white-space:nowrap}
.top a.on{background:var(--ink);color:#fff;border-color:var(--ink)}.top a.gh{margin-left:auto}
.top details{position:relative}.top summary{list-style:none;cursor:pointer;font-size:13.5px;padding:5px 11px;border-radius:999px;border:1px solid var(--line);background:var(--card)}
.top summary::-webkit-details-marker{display:none}.top details[open] .menu{display:flex}
.menu{display:none;position:absolute;top:36px;left:0;flex-direction:column;gap:4px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:8px;box-shadow:0 8px 24px rgba(0,0,0,.08);min-width:200px}
.menu a{border:0;border-radius:8px}.menu a:hover{background:var(--bg)}
.wrap{max-width:1320px;margin:0 auto;padding:22px 20px 60px;display:grid;grid-template-columns:260px minmax(0,1fr);gap:22px}
nav.toc{position:sticky;top:72px;align-self:start;max-height:calc(100vh - 90px);overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 12px;font-size:13px}
nav.toc ul{list-style:none;margin:0;padding-left:10px}nav.toc>div>ul{padding-left:0}nav.toc a{color:var(--ink2);text-decoration:none;display:block;padding:2px 4px;border-radius:6px}
nav.toc a:hover,nav.toc a.cur{color:var(--ink);background:var(--bg)}nav.toc .t{font-weight:700;margin:0 4px 6px;color:var(--ink)}
main{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:30px 38px;min-width:0}
main h1{font-size:28px;line-height:1.3;margin:0 0 12px}main h2{font-size:22px;margin:38px 0 10px;padding-top:12px;border-top:1px solid var(--grid)}
main h3{font-size:17px;margin:26px 0 8px}main h4{font-size:15px}
main a{color:#0A6FB0}main img{max-width:100%;height:auto;border-radius:10px;border:1px solid var(--line);background:#fff}
main table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;display:block;overflow-x:auto;max-width:100%;margin:10px 0 16px}
main th,main td{border-bottom:1px solid var(--grid);padding:6px 10px;vertical-align:top}main th{background:#F7F9FB;text-align:left;white-space:nowrap}
main{overflow-wrap:anywhere}main code{overflow-wrap:anywhere;font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--bg);padding:1px 5px;border-radius:4px}
main pre{background:#0F1720;color:#E6EDF3;padding:14px 16px;border-radius:10px;overflow:auto;font-size:12.5px;line-height:1.55}main pre code{background:none;color:inherit;padding:0;overflow-wrap:normal}
main blockquote{margin:12px 0;padding:8px 14px;border-left:4px solid var(--accent);background:#F4F9FD;border-radius:6px}
.hero{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:6px 0 22px}
.hero a{display:block;text-decoration:none;color:var(--ink);border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:linear-gradient(180deg,#fff,#F7FAFD)}
.hero a b{display:block;font-size:15px;margin-bottom:3px}.hero a span{font-size:12.5px;color:var(--ink2)}.hero a:hover{border-color:var(--accent)}
footer{color:var(--ink2);font-size:12.5px;margin-top:30px}
@media (max-width:900px){.wrap{grid-template-columns:1fr}nav.toc{position:static;max-height:none}main{padding:20px 16px}.top a.gh{margin-left:0}}
"""
JS = """
const links=[...document.querySelectorAll('nav.toc a')],heads=links.map(a=>document.getElementById(decodeURIComponent(a.hash.slice(1)))).filter(Boolean);
addEventListener('scroll',()=>{let c=null;for(const h of heads){if(h.getBoundingClientRect().top<90)c=h}links.forEach(a=>a.classList.toggle('cur',c&&decodeURIComponent(a.hash.slice(1))===c.id))},{passive:true});
"""


def rel(target, page):
    return os.path.relpath(target, os.path.dirname(page) or ".")


def rewrite(src, page, body):
    base = os.path.dirname(src)

    def fix(m):
        attr, url = m.group(1), html.unescape(m.group(2))
        if re.match(r"^(https?:|mailto:|#|data:)", url): return m.group(0)
        path, _, frag = url.partition("#")
        tgt = os.path.normpath(os.path.join(base, path)) if path else src
        if tgt in DOCS: new = rel(DOCS[tgt][0], page)
        elif tgt == DASH_SRC: new = rel(DASH_DST, page)
        elif tgt.lower().endswith(IMG) and (ROOT / tgt).exists():
            (SITE / tgt).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / tgt, SITE / tgt); new = rel(tgt, page)
        else:
            kind = "tree" if (ROOT / tgt).is_dir() else "blob"; new = f"{REPO}/{kind}/{BRANCH}/{tgt}"
        if frag: new += "#" + frag
        return f'{attr}="{html.escape(new, quote=True)}"'
    return re.sub(r'(href|src)="([^"]+)"', fix, body)


def menu(page, cur):
    items = "".join(f'<a href="{rel(dst, page)}">{nm}</a>' for s, (dst, nm) in DOCS.items() if s != "REPORT.md")
    return (f'<div class="top"><div class="in"><b>GloSea6 편의보정</b>'
            f'<a href="{rel("index.html", page)}" class="{"on" if cur == "REPORT.md" else ""}">종합 문서</a>'
            f'<a href="{rel(DASH_DST, page)}">검증 대시보드</a>'
            f'<a href="{rel(DASH_DST, page)}#raw">원시 대 보정</a>'
            f'<details><summary>세부 문서 ▾</summary><div class="menu">{items}</div></details>'
            f'<a class="gh" href="{REPO}">GitHub 저장소</a></div></div>')


def render(src):
    page, name = DOCS[src]
    text = (ROOT / src).read_text()
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists"],
                           extension_configs={"toc": {"slugify": slugify_unicode, "toc_depth": "2-3"}})
    body = rewrite(src, page, md.convert(text))
    title = re.search(r"^# (.+)$", text, re.M); title = title.group(1) if title else name
    hero = ""
    if src == "REPORT.md":
        body = re.sub(r"<h2 id=\"목차\">목차</h2>\s*<ol>.*?</ol>", "", body, count=1, flags=re.S)      # 왼쪽 목차가 대신한다
        hero = ('<div class="hero">'
                f'<a href="{DASH_DST}"><b>검증 대시보드 →</b><span>리드별 숙련도, 설정 판정, 신뢰도, 지도, 최근 발행분</span></a>'
                f'<a href="{DASH_DST}#raw"><b>원시 대 보정 →</b><span>GloSea6 원시 예측과 보정 예측의 CRPSS·RPSS·오차 비교</span></a>'
                f'<a href="docs/final_synthesis.html"><b>종합 검증 보고서 →</b><span>세 구현을 한 채점기로 다시 채점한 상세 결과</span></a>'
                f'<a href="docs/implementation_plan.html"><b>구현계획서 →</b><span>자료 점검, 실험 설계, 누설 방지, 선정 규칙</span></a></div>')
        body = body.replace("</h1>", "</h1>" + hero, 1)
    toc = f'<nav class="toc"><div class="t">{html.escape(name)}</div>{md.toc}</nav>'
    out = (f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>{html.escape(title)}</title><style>{CSS}</style></head><body>{menu(page, src)}<div class="wrap">{toc}<main>{body}'
           f'<footer>원본: <a href="{REPO}/blob/{BRANCH}/{src}">{src}</a> · 이 페이지는 <code>final_synthesis/src/09_site.py</code>가 만들었다.</footer></main></div>'
           f'<script>{JS}</script></body></html>')
    (SITE / page).parent.mkdir(parents=True, exist_ok=True); (SITE / page).write_text(out)
    return page


if __name__ == "__main__":
    if SITE.exists(): shutil.rmtree(SITE)
    SITE.mkdir()
    pages = [render(s) for s in DOCS]
    (SITE / "dashboard").mkdir(parents=True, exist_ok=True)
    d = (ROOT / DASH_SRC).read_text()
    bar = (f'<div style="position:sticky;top:0;z-index:20;background:#14171B;color:#fff;font:13px -apple-system,sans-serif;padding:7px 16px;display:flex;gap:16px;flex-wrap:wrap">'
           f'<a href="../index.html" style="color:#fff">← 종합 문서</a><a href="../docs/final_synthesis.html" style="color:#cfe6f7">종합 검증 보고서</a>'
           f'<a href="{REPO}" style="color:#cfe6f7;margin-left:auto">GitHub</a></div>')
    d = d.replace("<body>", "<body>" + bar, 1)
    (SITE / DASH_DST).write_text(d)
    (SITE / ".nojekyll").write_text("")
    print("site:", len(pages), "pages + dashboard", sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file()) // 1024, "KB")
