# ============================================================
# 밤샘 실험 4탄: V6_CC (학습하면서 노드가 늘어나는 구)
#
# 묻는 질문 세 가지
#   질문 1. 같은 최종 크기(노드 640개)라면, 처음부터 640개인 구보다 320개에서 "필요한 곳에" 자란 구가 나은가?
#   질문 2. 자랄 자리를 "바쁜 노드"로 고르는 게 "무작위"로 고르는 것보다 나은가? (어디에 늘리느냐가 중요한가)
#   질문 3. 학습 도구로 일정 없는 AdamW가 Adam + 코사인보다 나은가? (자라는 모델에 일정이 방해가 되는가)
#
# 조건: 20바퀴, 시드 3개, MNIST와 Fashion. 노드는 2·4·6·8·10바퀴 뒤에 64개씩 늘어 320 → 640
# 맨 끝에 질문별 자동 판정 + 새 노드가 구의 어디(겉면/중간/핵심)에 몰렸는지 표가 나와요.
#
# 실행: 저장소 폴더 안에서
#   pip install schedulefree        (일정 없는 AdamW. 처음 한 번만)
#   python run_overnight4.py
# 결과: result_overnight4.txt (실험 하나 끝날 때마다 표 추가), progress_log.txt
# 예상 시간: 자취방 GPU 약 2시간, Colab T4 약 6시간
# ============================================================

import os                            # 파일 확인
import time                          # 시간 재기
import traceback                     # 오류 내용 출력
import torch                         # PyTorch 본체
try:                                 # 저장소 폴더가 아닌 곳(예전 파일이 있는 홈 폴더 등)에서 실행했는지 확인
    from test_v6_3_efficiency import save_progress as _check   # 최신 파일에만 있는 기능
except ImportError:
    raise SystemExit('\n[안내] 예전 버전 파일을 불러왔어요. 저장소 폴더에서 실행하세요:\n'
                     '  cd ~\\ThisIsNotUltron\n  git pull\n  python run_overnight4.py\n')
import field_net_v6_cc as CC         # V6_CC 모델과 학습 함수
from run_overnight2 import get_data, set_nodes, SMOKE   # 데이터 불러오기, 노드 수 설정, 점검 모드
from test_v6_3_efficiency import table, save_progress   # 정리 표, 진행 기록

# --- 설정 ---
SEEDS = [0, 1, 2]                    # 시드 3개
EPOCHS = 20                          # 학습 바퀴 수
START, TARGET = 320, 640             # 처음 노드 수 → 최종 노드 수
GROW_AT = (2, 4, 6, 8, 10)           # 노드를 늘릴 바퀴 (그 바퀴가 끝난 뒤). 절반 이후는 자라지 않고 마무리 학습
SAVE_AS = 'result_overnight4.txt'    # 결과 파일
if SMOKE:                            # 코드 점검 모드 (OVERNIGHT_SMOKE=1)
    SEEDS, EPOCHS, GROW_AT = [0], 3, (1, 2)

# 비교할 모델들: (이름, 처음 노드 수, 자라는지, 고르는 방식, 학습 도구)
CONFIGS = [
    ('고정 320개 (Adam)', START, False, None, 'adam'),
    ('고정 640개 (Adam)', TARGET, False, None, 'adam'),
    ('V6_CC 바쁜 곳 (Adam)', START, True, 'busy', 'adam'),
    ('V6_CC 무작위 (Adam)', START, True, 'random', 'adam'),
    ('V6_CC 바쁜 곳 (일정 없는 AdamW)', START, True, 'busy', 'sf'),
    ('고정 640개 (일정 없는 AdamW)', TARGET, False, None, 'sf'),
]


def run_config(name, n0, grows, mode, opt_kind, train, test):
    # 한 설정을 시드별로 학습하고 결과 정리
    accs, secs, reports, p = [], [], [], 0
    for seed in SEEDS:
        torch.manual_seed(seed)                              # 무작위 출발점 고정
        set_nodes(n0)                                        # 처음 노드 수
        try:
            model = CC.SphereCC()                            # V6_CC 모델 (안 자라면 일반 v6.6 + 줄무늬 눈과 같음)
            set_nodes(1280)
            p, acc, sec = CC.train_cc(model, train, test, epochs=EPOCHS,
                                      grow_at=GROW_AT if grows else (), grow_to=TARGET if grows else None,
                                      mode=mode or 'busy', opt_kind=opt_kind, log=print)
        except Exception:                                    # 오류가 나면 이 설정만 건너뜀
            set_nodes(1280)
            print(f'  {name} seed={seed}: 오류 → 이 설정은 건너뜀')
            traceback.print_exc()
            save_progress(f'{name} | 오류로 건너뜀')
            return {'name': name, 'params': p, 'accs': None}
        accs.append(acc)
        secs.append(sec)
        rep = CC.growth_report(model)                        # 새 노드가 어디에 생겼는지
        if rep:
            reports.append(rep)
        print(f'  {name} seed={seed}: {acc:.4f}  ({sec / 60:.1f}분, 노드 {model.n}개)')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                         # GPU 메모리 비우기
    mean = sum(accs) / len(accs)
    sd = (sum((a - mean) ** 2 for a in accs) / len(accs)) ** 0.5   # 시드별 흩어짐
    r = {'name': name, 'params': p, 'accs': accs, 'mean': mean, 'sd': sd,
         'min': min(accs), 'max': max(accs), 'sec': sum(secs) / len(secs)}
    if reports:                                              # 성장 위치 평균
        r['growth'] = {k: sum(x[k] for x in reports) / len(reports) for k in reports[0]}
    save_progress(f'{name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f} | 시드별 '
                  + ' '.join(f'{a:.4f}' for a in accs))
    return r


def find(results, name):
    # 이름으로 결과 찾기
    for r in results:
        if r['name'] == name and r['accs'] is not None:
            return r
    return None


def verdict(a, b):
    # a가 b보다: 범위가 안 겹치게 높으면 이김, 안 겹치게 낮으면 짐, 겹치면 비김
    if a is None or b is None:
        return '결과 없음'
    if a['min'] > b['max']:
        return '이김'
    if a['max'] < b['min']:
        return '짐'
    return '비김'


ALL_TABLES, VERDICTS = [], []        # 이번 실행의 표, 판정 줄


def save_table(text):
    # 표를 화면에 보여 주고 파일에 덧붙임 (드라이브가 있으면 드라이브에도)
    ALL_TABLES.append(text)
    print('\n' + text + '\n')
    targets = [SAVE_AS] + (['/content/drive/MyDrive/' + SAVE_AS] if os.path.isdir('/content/drive/MyDrive') else [])
    for path in targets:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(text + '\n\n')


if __name__ == '__main__':
    t_all = time.time()
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(f'##### 밤샘 실험 4탄 (V6_CC) 시작: {time.strftime("%Y-%m-%d %H:%M")} {"(점검 모드)" if SMOKE else ""}\n\n')
    if CC.schedulefree is None:                              # 일정 없는 AdamW가 없으면 알려 주고 그 설정만 빠짐
        print('[안내] schedulefree가 설치되지 않아 "일정 없는 AdamW" 설정은 건너뛰어요. 설치: pip install schedulefree')
    for ds in ['FashionMNIST', 'MNIST']:
        train, test = get_data(ds)
        res = []
        for name, n0, grows, mode, opt_kind in CONFIGS:
            if opt_kind == 'sf' and CC.schedulefree is None:
                continue
            print(f'\n===== {ds}: {name} =====\n')
            res.append(run_config(name, n0, grows, mode, opt_kind, train, test))
        notes = ['흩어짐(표준편차): ' + ' / '.join(f'{r["name"]} {r["sd"]:.4f}' for r in res if r['accs']),
                 f'V6_CC = 노드 {START}개에서 시작해 {", ".join(map(str, GROW_AT))}바퀴 뒤마다 늘려 {TARGET}개. 줄무늬 눈(시작 3) 포함',
                 '고정 = 처음부터 끝까지 그 노드 수. Adam은 코사인 학습률, 일정 없는 AdamW는 학습률 일정 없음']
        save_table(table(f'실험 4탄. V6_CC ({ds}, {EPOCHS}바퀴, 시드 {len(SEEDS)}개)', res, '고정 640개 (Adam)', notes))
        # --- 새 노드가 생긴 곳 ---
        lines = ['=' * 90, f' 새 노드가 생긴 곳 ({ds}, 시드 평균. 처음 구성: 겉면 20% / 중간 40% / 핵심 40%, 억제 20%)', '=' * 90]
        for r in res:
            g = r.get('growth')
            if g:
                lines.append(f' {r["name"]:30s} | 겉면 {g["surface"] * 100:4.0f}% | 중간 {g["middle"] * 100:4.0f}% | '
                             f'핵심 {g["core"] * 100:4.0f}% | 억제 노드 {g["inh"] * 100:4.0f}%')
        lines.append(' 바쁜 곳 방식이 처음 구성과 크게 다르면, 모델이 특정 영역에 일을 몰아서 맡긴다는 뜻')
        lines.append('=' * 90)
        save_table('\n'.join(lines))
        # --- 질문별 판정 ---
        q1 = verdict(find(res, 'V6_CC 바쁜 곳 (Adam)'), find(res, '고정 640개 (Adam)'))
        q2 = verdict(find(res, 'V6_CC 바쁜 곳 (Adam)'), find(res, 'V6_CC 무작위 (Adam)'))
        q3 = verdict(find(res, 'V6_CC 바쁜 곳 (일정 없는 AdamW)'), find(res, 'V6_CC 바쁜 곳 (Adam)'))
        VERDICTS += [f'질문 1 ({ds}): 자란 640개 vs 처음부터 640개 = {q1}',
                     f'질문 2 ({ds}): 바쁜 곳 vs 무작위 = {q2}',
                     f'질문 3 ({ds}): 일정 없는 AdamW vs Adam+코사인 (V6_CC) = {q3}']
    total = (time.time() - t_all) / 60
    save_table('\n'.join(['=' * 90, ' 판정 요약 (이김/비김/짐 = 시드별 범위가 겹치는지로 판정)', '=' * 90]
                         + [' ' + v for v in VERDICTS] + ['=' * 90]))
    print('\n\n' + '#' * 90 + '\n 이번 실행 결과 전체 요약\n' + '#' * 90)   # 맨 끝: 이번 실행의 표 전부
    for t in ALL_TABLES:
        print('\n' + t)
    print(f'\n모든 실험 끝 ({total:.0f}분). 결과는 {SAVE_AS}에 모여 있어요.')
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(f'##### 밤샘 실험 4탄 끝: {time.strftime("%Y-%m-%d %H:%M")} (총 {total:.0f}분)\n\n')
