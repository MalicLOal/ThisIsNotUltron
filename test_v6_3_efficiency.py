# ============================================================
# 효율 확인 실험 3종 세트 (v6.3 구조, 퍼짐 4번)
#
# 실험 A. 작은 구가 진짜 효율적인가? (MNIST)
#   - 구형 노드 320개 (12,170개)  vs  파라미터를 맞춘 MLP (h=15, 11,935개)
#
# 실험 B. 큰 구의 흔들림을 잡을 수 있나? (MNIST)
#   - 노드 2,560개, 장 시작 세기를 노드 수에 맞춰 줄임 (1,280개 기준 → 2,560개면 절반)
#   - 비교: MLP h=122 (97,000개). 세기 조절 안 한 지난 결과(0.9718, 범위 0.9655~0.9789)는 참고로 표시
#
# 실험 C. 어려운 문제에서는 클수록 좋아지나? (Fashion-MNIST, 옷/신발 사진 10종류)
#   - 구형 노드 320 / 1,280 / 2,560개(세기 조절)  vs  MLP h=15, h=61, h=122 (각 구와 크기 맞춤)
#
# 실행: field_net_v6_3.py, test_v6_3_nodes.py와 같은 폴더에 두고  python test_v6_3_efficiency.py
# 모든 실험이 끝나면 맨 마지막에 A, B, C 정리 표가 차례로 나오고 result_efficiency_v6_3.txt에도 저장됨
# ============================================================

import math                          # 로그 계산용
import time                          # 학습에 걸린 시간을 재는 도구
import torch                         # PyTorch 본체
from torchvision import datasets, transforms   # MNIST, Fashion-MNIST 데이터
import field_net_v6_3 as M           # v6.3 모델과 학습 함수
from test_v6_3_nodes import make_sphere, sphere_params, mlp_params, matching_mlp_width, pad   # 노드 수 실험에서 만든 도구들 재사용

SEEDS = [0, 1, 2]                    # 시드 목록 (너무 오래 걸리면 [0]으로 줄이기)
SAVE_AS = 'result_efficiency_v6_3.txt'   # 마지막 정리 표를 저장할 파일 이름
RUN_A, RUN_B, RUN_C = True, True, True   # 실험별 켜기/끄기 (False로 바꾸면 그 실험은 건너뜀)


def make_sphere_scaled(n_total):
    # 노드 수에 맞춰 장의 시작 세기를 줄인 구형 모델
    # 이유: 노드가 많으면 한 노드에 신호를 보내는 이웃도 많아져서, 같은 세기면 받는 신호 합이 너무 커짐
    model = make_sphere(n_total)                    # 보통 v6.3 구 만들기
    shift = math.log(1280 / n_total)                # 1,280개 기준 비율의 로그 (2,560개면 log(0.5))
    with torch.no_grad():                           # 학습이 아니라 시작값을 직접 고치는 거라 기울기 계산은 끔
        model.a_exc += shift                        # 흥분 세기(log로 저장됨)에 더하기 = 실제 세기에 비율 곱하기
        model.a_inh += shift                        # 억제 세기도 똑같이
    return model


def loaders(name):
    # 데이터셋 이름('MNIST' 또는 'FashionMNIST')으로 학습용/시험용 묶음 만들기
    tf = transforms.ToTensor()                      # 이미지를 0~1 숫자로 바꾸는 변환
    data = getattr(datasets, name)                  # 이름으로 데이터셋 종류 고르기
    train = torch.utils.data.DataLoader(data('data', True, tf, download=True), batch_size=128, shuffle=True)   # 학습용
    test = torch.utils.data.DataLoader(data('data', False, tf, download=True), batch_size=1000)               # 시험용
    return train, test


def compare(results, name, make_model, train, test):
    # 같은 모델을 시드만 바꿔 여러 번 학습하고, 평균과 범위를 results 목록에 기록
    accs, secs, p = [], [], 0                       # 시드별 정확도, 걸린 시간, 파라미터 수
    for seed in SEEDS:                              # 시드 하나씩
        torch.manual_seed(seed)                     # 무작위 출발점 고정
        model = None                                # 모델 자리 (실패해도 지울 수 있게 미리 비워 둠)
        try:
            model = make_model()                    # 모델 만들기
            t0 = time.time()                        # 시작 시각
            p, acc = M.run(model, train, test)      # v6.3과 같은 방식으로 학습 + 평가
            secs.append(time.time() - t0)           # 걸린 시간 기록
        except torch.cuda.OutOfMemoryError:         # GPU 메모리가 모자라면
            print(f'  {name}: GPU 메모리 부족 → 이 모델은 건너뜀\n')
            model = None                            # 만들던 모델 버리기
            torch.cuda.empty_cache()                # GPU 메모리 비우기
            results.append({'name': name, 'params': p, 'accs': None})   # 건너뛴 표시
            return
        accs.append(acc)                            # 정확도 기록
        print(f'  {name} seed={seed}: {acc:.4f}  ({secs[-1] / 60:.1f}분)')
        model = None                                # 다 쓴 모델 버리기
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                # GPU 메모리 비우기
    mean = sum(accs) / len(accs)                    # 평균
    print(f'{name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f}\n')
    results.append({'name': name, 'params': p, 'accs': accs, 'mean': mean,
                    'min': min(accs), 'max': max(accs), 'sec': sum(secs) / len(secs)})   # 정리 표에 쓸 결과
    save_progress(f'{name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f} | 시드별 '
                  + ' '.join(f'{a:.4f}' for a in accs))     # 모델 하나 끝날 때마다 바로 파일에 적어 둠 (중간에 끊겨도 남게)


def save_progress(line):
    # 결과 한 줄을 progress_log.txt 끝에 덧붙임. 구글 드라이브가 연결돼 있으면 드라이브에도 같이 적음
    import os, time                                 # 폴더 확인, 시각
    stamp = time.strftime('%m-%d %H:%M')            # 적은 시각 (예: 11-30 17:55)
    targets = ['progress_log.txt']                  # 지금 폴더
    if os.path.isdir('/content/drive/MyDrive'):     # Colab에서 구글 드라이브를 연결했으면
        targets.append('/content/drive/MyDrive/progress_log.txt')   # 드라이브에도 (런타임이 바뀌어도 안 지워짐)
    for path in targets:
        with open(path, 'a', encoding='utf-8') as f:   # 'a' = 이어서 쓰기 (지우지 않음)
            f.write(f'[{stamp}] {line}\n')


def table(title, results, base_name, notes):
    # 결과 목록을 표 글자로 만들기. base_name = 판정 기준이 되는 모델 이름
    base = next(r for r in results if r['name'] == base_name)   # 기준 모델 찾기
    bar = '=' * 104                                 # 구분선
    lines = [bar, ' ' + title, bar]                 # 제목
    lines.append(' ' + pad('모델', 30) + '| ' + pad('파라미터', 9) + '| ' + pad('평균', 7) + '| '
                 + pad('범위', 14) + '| ' + pad('기준과 차이', 12) + '| ' + pad('1개 학습', 9) + '| 판정')   # 머리줄
    lines.append('-' * 104)
    for r in results:                               # 모델 하나씩
        if r['accs'] is None:                       # 메모리 부족으로 못 돌린 모델
            lines.append(' ' + pad(r['name'], 30) + '| GPU 메모리 부족으로 건너뜀')
            continue
        if base['accs'] is None:                    # 기준 모델이 못 돌았으면 판정 불가
            verdict, diff = '-', 0.0
        else:
            diff = r['mean'] - base['mean']         # 기준과의 평균 차이
            if r is base:
                verdict = '기준'
            elif r['min'] > base['max']:            # 내 최저점 > 기준 최고점 → 범위 안 겹치게 이김
                verdict = '이김 (범위 안 겹침)'
            elif r['max'] < base['min']:            # 내 최고점 < 기준 최저점 → 확실히 짐
                verdict = '짐 (범위 안 겹침)'
            else:                                   # 범위가 겹치면 비김
                verdict = '비김 (범위 겹침)'
        lines.append(' ' + pad(r['name'], 30)
                     + '| ' + pad(f'{r["params"]:,}', 9)                       # 파라미터 수
                     + '| ' + pad(f'{r["mean"]:.4f}', 7)                       # 평균
                     + '| ' + pad(f'{r["min"]:.4f}~{r["max"]:.4f}', 14)        # 범위
                     + '| ' + pad(f'{diff:+.4f}', 12)                          # 기준과 차이
                     + '| ' + pad(f'{r["sec"] / 60:.1f}분', 9)                 # 시드 하나 학습 시간
                     + '| ' + verdict)                                         # 판정
    lines.append('-' * 104)
    lines.append(' 시드별: ' + ' / '.join(f'{r["name"]} ' + ' '.join(f'{a:.4f}' for a in r['accs'])
                                       for r in results if r['accs'] is not None))
    lines += [' ' + n for n in notes]               # 실험별 설명 줄
    lines.append(bar)
    return '\n'.join(lines)                         # 하나의 글로 합쳐서 돌려줌


def main():
    tables = []                                     # 마지막에 보여 줄 표들
    h_small = matching_mlp_width(sphere_params(320))   # 노드 320개 구와 크기가 같은 MLP 폭 (15)
    h_mid = matching_mlp_width(sphere_params(1280))    # 노드 1,280개 구와 크기가 같은 MLP 폭 (61)
    h_big = matching_mlp_width(sphere_params(2560))    # 노드 2,560개 구와 크기가 같은 MLP 폭 (122)

    # ---------------- 실험 A ----------------
    if RUN_A:
        print('===== 실험 A: 작은 구 vs 같은 크기 MLP (MNIST) =====\n')
        train, test = loaders('MNIST')
        res = []
        compare(res, f'MLP h={h_small}', lambda: M.small_mlp(h_small), train, test)
        compare(res, '구형 노드 320개', lambda: make_sphere(320), train, test)
        tables.append(table('실험 A. 작은 구 vs 같은 크기 MLP (MNIST)', res, f'MLP h={h_small}',
                            ['볼 점: 구가 범위 안 겹치게 이기면 "같은 파라미터로 더 잘한다"를 보여 줌',
                             '참고: 지난번 MLP h=122 (97,000개, 8배 큼) 평균 0.9741']))

    # ---------------- 실험 B ----------------
    if RUN_B:
        print('===== 실험 B: 큰 구 + 장 세기 조절 (MNIST) =====\n')
        train, test = loaders('MNIST')
        res = []
        compare(res, f'MLP h={h_big}', lambda: M.small_mlp(h_big), train, test)
        compare(res, '구형 노드 2,560개 (세기 조절)', lambda: make_sphere_scaled(2560), train, test)
        tables.append(table('실험 B. 큰 구 + 장 세기 조절 (MNIST)', res, f'MLP h={h_big}',
                            ['참고: 세기 조절 안 한 노드 2,560개 (지난번) 평균 0.9718, 범위 0.9655~0.9789',
                             '볼 점: 범위(흔들림)가 좁아지고 평균이 오르는지']))

    # ---------------- 실험 C ----------------
    if RUN_C:
        print('===== 실험 C: Fashion-MNIST에서 크기별 비교 =====\n')
        train, test = loaders('FashionMNIST')
        res = []
        compare(res, f'MLP h={h_small}', lambda: M.small_mlp(h_small), train, test)
        compare(res, '구형 노드 320개', lambda: make_sphere(320), train, test)
        compare(res, f'MLP h={h_mid}', lambda: M.small_mlp(h_mid), train, test)
        compare(res, '구형 노드 1,280개', lambda: make_sphere(1280), train, test)
        compare(res, f'MLP h={h_big}', lambda: M.small_mlp(h_big), train, test)
        compare(res, '구형 노드 2,560개 (세기 조절)', lambda: make_sphere_scaled(2560), train, test)
        tables.append(table('실험 C. Fashion-MNIST 크기별 비교 (기준: 가장 큰 MLP)', res, f'MLP h={h_big}',
                            [f'크기 짝: 구 320 ↔ MLP h={h_small} / 구 1,280 ↔ MLP h={h_mid} / 구 2,560 ↔ MLP h={h_big}',
                             '볼 점: 같은 크기끼리 구가 이기는지, 구가 커질수록 정확도가 오르는지',
                             '참고: v4 Fashion에서는 "가까운 것끼리 매끄럽게" 가정 때문에 MLP에 졌었음']))

    # ---------------- 마지막 정리 ----------------
    text = '\n\n'.join(tables)                      # 표들을 빈 줄로 이어 붙임
    print('\n' + text)                              # 화면에 출력
    with open(SAVE_AS, 'w', encoding='utf-8') as f: # 파일로 저장
        f.write(text + '\n')
    print(f' → 이 표들을 {SAVE_AS} 파일에도 저장했어요.')


if __name__ == '__main__':
    main()
