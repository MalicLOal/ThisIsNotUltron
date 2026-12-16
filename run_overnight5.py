# ============================================================
# 실험 5탄: "큰 구는 왜 덜 좋아지나?" + 자라는 구 오래 학습
#
# CIFAR-10에서 노드를 4배(320 → 1,280개) 늘렸을 때
#   구는 약 6%p, CNN은 약 10%p 올랐어요. 커질수록 CNN이 따라잡아요.
#
# A. 크기 사다리 (CIFAR-10, 늘리기 있음)
#    노드 640개, 2,560개 구와 같은 크기 CNN을 추가로 돌려서
#    320 → 640 → 1,280 → 2,560 으로 갈 때 두 모델이 어떻게 좋아지는지 그래프로 볼 수 있게 함
#    (320개, 1,280개는 CIFAR-10 실험 결과를 그대로 씀)
#
# B. 원인 찾기 (CIFAR-10, 늘리기 있음, 노드 1,280개)
#    가설 1. 공부 시간이 모자라다       → 40바퀴 학습 (CNN도 같이 40바퀴)
#    가설 2. 노드가 너무 붐빈다          → 장(연결 범위) 반지름 x 0.63
#            (장 크기가 노드 수와 상관없이 고정이라, 노드가 4배 많으면 한 노드가 4배 많은 이웃과 연결됨.
#             0.63배로 줄이면 320개 구일 때와 이웃 수가 비슷해짐)
#    가설 3. 눈이 너무 겹친다            → 눈(이미지에서 보는 범위) 반지름 x 0.5
#    가설 2+3 함께
#
# C. 자라는 구 오래 학습 (Fashion-MNIST, 미뤄 둔 실험)
#    320개에서 640개로 자라는 구 vs 처음부터 640개인 구, 40바퀴와 60바퀴 (20바퀴는 4탄 결과)
#    늦게 생긴 노드가 배울 시간이 생기면 따라잡는지 확인
#
# 실행: 저장소 폴더 안에서  python run_overnight5.py
# 결과: result_overnight5.txt, progress_log.txt
# 예상 시간: 자취방 GPU 약 2시간 30분
# ============================================================

import math                          # 로그
import time                          # 시간 재기
import traceback                     # 오류 내용 출력
import torch                         # PyTorch 본체
try:                                 # 저장소 폴더가 아닌 곳에서 실행했는지 확인
    from test_v6_3_efficiency import save_progress as _check
except ImportError:
    raise SystemExit('\n[안내] 예전 버전 파일을 불러왔어요. 저장소 폴더에서 실행하세요:\n'
                     '  cd ~\\ThisIsNotUltron\n  git pull\n  python run_overnight5.py\n')
import run_cifar10 as C              # CIFAR-10 실험 부품 (컬러 구, 강한 CNN, 데이터, 늘리기, 학습)
import field_net_v6_cc as CC         # 자라는 구 (V6_CC)
from run_overnight2 import get_data, set_nodes, SMOKE   # Fashion 데이터, 노드 수 바꾸기, 점검 모드
from test_v6_3_efficiency import table, save_progress   # 정리 표, 진행 기록

SEEDS = [0, 1, 2]                    # 시드 3개
EP = 20                              # 기본 학습 바퀴
EP_LONG = 40                         # 가설 1: 긴 학습 바퀴
CC_EPOCHS = [40, 60]                 # C: 자라는 구 학습 바퀴들
GROW_AT = (2, 4, 6, 8, 10)           # C: 노드를 늘릴 바퀴 (4탄과 같음)
SAVE_AS = 'result_overnight5.txt'    # 결과 파일
if SMOKE:                            # 코드 점검 모드 (OVERNIGHT_SMOKE=1)
    SEEDS, EP, EP_LONG, CC_EPOCHS, GROW_AT = [0], 1, 2, [2], (1,)

# CIFAR-10 실험에서 이미 나온 결과 (늘리기 있음, 20바퀴, 시드 3개 평균) → 크기 사다리 그래프에 같이 씀
PREV = {'구 320개': (11862, 0.6146), '구 1,280개': (47382, 0.6822),
        'CNN (1.2만)': (11804, 0.5733), 'CNN (4.7만)': (47236, 0.6779)}


def sphere(nodes, field=1.0, eye=1.0):
    # 컬러 구 만들기. field = 장 반지름 배율, eye = 눈 반지름 배율
    def make():
        set_nodes(nodes)                                     # 노드 수 정하기
        try:
            m = C.ColorSphere(color=True)                    # CIFAR-10 실험과 같은 컬러 구
        finally:
            set_nodes(1280)                                  # 다른 모델에 영향 없게 되돌림
        with torch.no_grad():
            m.r_exc.add_(math.log(field))                    # 장 반지름(log)에 배율 더하기 = 반지름 x field
            m.eye_r.add_(math.log(eye))                      # 눈 반지름(log)에 배율 더하기 = 반지름 x eye
        return m
    return make


def cnn(c1, c2, target):
    # 파라미터 수가 target에 가장 가까운 강한 CNN 만들기
    h = C.matched_cnn(target, c1, c2)                        # 은닉층 크기 찾기
    return lambda: C.strong_cnn(c1, c2, h)


def run(results, name, make_model, train, test, epochs, aug=True):
    # CIFAR-10 모델 하나를 시드별로 학습하고 결과 정리
    accs, secs, p = [], [], 0
    for seed in SEEDS:
        torch.manual_seed(seed)                              # 무작위 출발점 고정
        try:
            p, acc, sec = C.train_eval(make_model(), train, test, epochs, aug)   # 학습 + 평가
        except Exception:                                    # 오류가 나면 이 설정만 건너뜀
            print(f'  {name} seed={seed}: 오류 → 건너뜀')
            traceback.print_exc()
            results.append({'name': name, 'params': p, 'accs': None})
            return
        accs.append(acc)
        secs.append(sec)
        print(f'  {name} seed={seed}: {acc:.4f}  ({sec / 60:.1f}분)')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                         # GPU 메모리 정리
    add(results, name, p, accs, secs)


def run_cc(results, name, grows, train, test, epochs):
    # 자라는 구 / 고정 구를 시드별로 학습하고 결과 정리 (Fashion)
    accs, secs, p = [], [], 0
    for seed in SEEDS:
        torch.manual_seed(seed)
        set_nodes(320 if grows else 640)                     # 자라면 320개에서, 아니면 640개로 시작
        try:
            model = CC.SphereCC()                            # V6_CC 모델 (줄무늬 눈 포함)
            set_nodes(1280)
            p, acc, sec = CC.train_cc(model, train, test, epochs=epochs,
                                      grow_at=GROW_AT if grows else (), grow_to=640 if grows else None,
                                      mode='busy', opt_kind='adam', log=print)
        except Exception:
            set_nodes(1280)
            print(f'  {name} seed={seed}: 오류 → 건너뜀')
            traceback.print_exc()
            results.append({'name': name, 'params': p, 'accs': None})
            return
        accs.append(acc)
        secs.append(sec)
        print(f'  {name} seed={seed}: {acc:.4f}  ({sec / 60:.1f}분, 노드 {model.n}개)')
    add(results, name, p, accs, secs)


def add(results, name, p, accs, secs):
    # 시드별 결과를 평균·범위로 정리해서 목록에 넣고 진행 기록 남기기
    mean = sum(accs) / len(accs)
    results.append({'name': name, 'params': p, 'accs': accs, 'mean': mean,
                    'min': min(accs), 'max': max(accs), 'sec': sum(secs) / len(secs)})
    save_progress(f'5탄 {name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f}')


def verdict(a, b):
    # 범위가 안 겹치게 높으면 이김, 낮으면 짐, 겹치면 비김
    if not a or not b or a.get('accs') is None or b.get('accs') is None:
        return '결과 없음'
    return '이김' if a['min'] > b['max'] else ('짐' if a['max'] < b['min'] else '비김')


def write(text):
    # 결과 파일에 덧붙이고 화면에도 출력
    print('\n' + text + '\n')
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(text + '\n\n')


if __name__ == '__main__':
    t_all = time.time()
    tables, verdicts = [], []
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(f'##### 실험 5탄 시작: {time.strftime("%Y-%m-%d %H:%M")} {"(점검 모드)" if SMOKE else ""}\n\n')
    train, test = C.get_cifar()                              # CIFAR-10 (이미 받아 둔 data/ 폴더 사용)

    # ---------- A. 크기 사다리 ----------
    res = []
    run(res, 'CNN (2.4만)', cnn(6, 12, 23702), train, test, EP)
    run(res, '구 640개', sphere(640), train, test, EP)
    run(res, 'CNN (9.5만)', cnn(12, 24, 94742), train, test, EP)
    run(res, '구 2,560개', sphere(2560), train, test, EP)
    prev = '  /  '.join(f'{k} {v[1]:.4f} ({v[0]:,}개)' for k, v in PREV.items())
    t = table(f'A. 크기 사다리: CIFAR-10, 늘리기 있음, {EP}바퀴, 시드 {len(SEEDS)}개', res, 'CNN (2.4만)',
              ['CNN은 크기마다 필터 수를 키우고 은닉층으로 파라미터를 구와 맞춤 (2.4만: 필터 6·12, 9.5만: 필터 12·24)',
               f'참고 (CIFAR-10 실험, 같은 조건): {prev}'])
    tables.append(t)
    write(t)
    r = {x['name']: x for x in res}
    verdicts.append(f'A. 2.4만급: 구 640개 vs CNN = {verdict(r.get("구 640개"), r.get("CNN (2.4만)"))}')
    verdicts.append(f'A. 9.5만급: 구 2,560개 vs CNN = {verdict(r.get("구 2,560개"), r.get("CNN (9.5만)"))}')
    ladder = ['크기 사다리 (평균 정확도, 그래프용)']           # 크기별로 한 줄씩 정리
    for size, s_name, c_name in [('1.2만', '구 320개', 'CNN (1.2만)'), ('2.4만', '구 640개', 'CNN (2.4만)'),
                                 ('4.7만', '구 1,280개', 'CNN (4.7만)'), ('9.5만', '구 2,560개', 'CNN (9.5만)')]:
        s = PREV[s_name][1] if s_name in PREV else (r.get(s_name) or {}).get('mean')
        c = PREV[c_name][1] if c_name in PREV else (r.get(c_name) or {}).get('mean')
        ladder.append(f'  {size}: 구 {s if s is None else f"{s:.4f}"} / CNN {c if c is None else f"{c:.4f}"}')
    write('\n'.join(ladder))

    # ---------- B. 원인 찾기 ----------
    res = []
    run(res, f'CNN (4.7만) {EP_LONG}바퀴', cnn(8, 16, 47382), train, test, EP_LONG)
    run(res, f'구 1,280개 {EP_LONG}바퀴', sphere(1280), train, test, EP_LONG)
    run(res, '구 1,280개 장 x0.63', sphere(1280, field=0.63), train, test, EP)
    run(res, '구 1,280개 눈 x0.5', sphere(1280, eye=0.5), train, test, EP)
    run(res, '구 1,280개 장 x0.63 + 눈 x0.5', sphere(1280, field=0.63, eye=0.5), train, test, EP)
    t = table(f'B. 원인 찾기: CIFAR-10, 늘리기 있음, 노드 1,280개, 시드 {len(SEEDS)}개', res, f'CNN (4.7만) {EP_LONG}바퀴',
              [f'기준점 (CIFAR-10 실험, {EP}바퀴): 구 1,280개 0.6822 / CNN (4.7만) 0.6779',
               '장 x0.63 = 연결 범위를 줄여 320개 구와 이웃 수를 비슷하게 / 눈 x0.5 = 이미지에서 보는 범위를 절반으로'])
    tables.append(t)
    write(t)
    r = {x['name']: x for x in res}
    base = {'accs': [0.6815, 0.6827, 0.6825], 'min': 0.6815, 'max': 0.6827}   # CIFAR-10 실험의 구 1,280개 (20바퀴)
    verdicts.append(f'B. 40바퀴: 구 vs CNN = {verdict(r.get(f"구 1,280개 {EP_LONG}바퀴"), r.get(f"CNN (4.7만) {EP_LONG}바퀴"))}')
    for k in ['장 x0.63', '눈 x0.5', '장 x0.63 + 눈 x0.5']:
        verdicts.append(f'B. {k} vs 원래 구 (20바퀴) = {verdict(r.get(f"구 1,280개 {k}"), base)}')

    # ---------- C. 자라는 구 오래 학습 ----------
    f_train, f_test = get_data('FashionMNIST')               # Fashion-MNIST
    res = []
    for ep in CC_EPOCHS:
        run_cc(res, f'처음부터 640개 {ep}바퀴', False, f_train, f_test, ep)
        run_cc(res, f'320→640 자라는 구 {ep}바퀴', True, f_train, f_test, ep)
    t = table(f'C. 자라는 구 오래 학습: Fashion-MNIST, 코사인, 시드 {len(SEEDS)}개', res, f'처음부터 640개 {CC_EPOCHS[0]}바퀴',
              [f'자라는 구 = {", ".join(map(str, GROW_AT))}바퀴 뒤마다 바쁜 노드를 나눠 320 → 640개 (4탄과 같음)',
               '20바퀴 (4탄): 처음부터 640개 0.9069 / 자라는 구 0.9050'])
    tables.append(t)
    write(t)
    r = {x['name']: x for x in res}
    for ep in CC_EPOCHS:
        verdicts.append(f'C. {ep}바퀴: 자라는 구 vs 처음부터 640개 = '
                        f'{verdict(r.get(f"320→640 자라는 구 {ep}바퀴"), r.get(f"처음부터 640개 {ep}바퀴"))}')

    # ---------- 판정 요약 ----------
    judge = '\n'.join(['=' * 80, ' 판정 요약', '=' * 80] + [' ' + v for v in verdicts] + ['=' * 80])
    total = (time.time() - t_all) / 60
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(judge + f'\n\n##### 끝: {time.strftime("%Y-%m-%d %H:%M")} (총 {total:.0f}분)\n\n')
    print('\n\n' + '#' * 80 + '\n 이번 실행 결과 전체 요약\n' + '#' * 80)   # 맨 끝: 이번 실행의 표 전부
    for t in tables:
        print('\n' + t)
    print('\n' + judge + f'\n\n모든 실험 끝 ({total:.0f}분). 결과는 {SAVE_AS}에 있어요.')
