# ============================================================
# 노드 수 늘리기 실험 (v6.3 구조 그대로, 노드 수만 바꿈)
#
# 질문: 노드를 늘리면 파라미터는 노드 수만큼만 늘지만, 연결 쌍은 노드 수의 제곱으로 늘어남.
#       그러면 "커질수록 파라미터 대비 이득이 커지나?"
#
# 비교하는 모델 (총 5개)
#   - 구형 v6.3: 노드 320 / 640 / 1,280 / 2,560개 (4개)
#   - MLP 1개: 가장 큰 구(2,560개)와 파라미터 수를 맞춘 것
#
# 영역 비율은 원래 v6.3과 같게 유지: 겉면 20% / 중간 40% / 핵심 40%
#   (1,280개일 때 256 / 512 / 512 → 원래 v6.3과 똑같은 모델)
#
# 실행: field_net_v6_3.py와 같은 폴더에 두고  python test_v6_3_nodes.py
# 주의: 노드가 2배가 되면 계산량은 약 4배. 2,560개는 1,280개보다 많이 느리고 GPU 메모리도 많이 씀.
#       메모리가 모자라면 그 모델만 건너뛰고 나머지는 계속 돌아감.
# ============================================================

import time                          # 학습에 걸린 시간을 재는 도구
import torch                         # PyTorch 본체
from torchvision import datasets, transforms   # MNIST 데이터
import field_net_v6_3 as M           # v6.3 파일을 통째로 불러옴 (모델, 학습 함수 등을 M.이름 으로 씀)

# --- 실험 설정 ---
NODE_COUNTS = [320, 640, 1280, 2560]   # 시험할 전체 노드 수 (작은 것부터)
STEPS = 4                            # 퍼짐 횟수 (v6.3에서 가장 좋았던 4번)
SEEDS = [0, 1, 2]                    # 시드 목록 (너무 오래 걸리면 [0]으로 줄이기)
SAVE_AS = 'result_nodes_v6_3.txt'    # 마지막 정리 표를 저장할 파일 이름


def sphere_params(n):
    # 구형 v6.3의 파라미터 수 공식 (모델을 실제로 만들지 않고 미리 계산)
    #   노드 하나당 28개: 눈 덩어리 6 + 장 중심 6 + 장 반경 6 + 회전 4 + 세기 2 + 증폭률 1 + 기본값 1 + 브레이크 1 + 회복 1
    #   + 출력층: 노드 n개 → 숫자 10개 연결 (n x 10) + 출력 기본값 10
    return 28 * n + 10 * n + 10      # = 38n + 10  (1,280개 → 48,650개, 실제 결과와 같음)


def mlp_params(h):
    # MLP(입력 784 → 숨은 노드 h → 출력 10)의 파라미터 수
    return 784 * h + h + h * 10 + 10  # 첫 연결 + 첫 기본값 + 둘째 연결 + 둘째 기본값


def matching_mlp_width(target):
    # 파라미터 수가 target과 가장 가까운 MLP의 숨은 노드 수 h를 찾음
    return min(range(1, 2000), key=lambda h: abs(mlp_params(h) - target))   # 1~1999 중 차이가 제일 작은 h


def make_sphere(n_total):
    # v6.3 모델은 파일 맨 위의 N_SURF, N_MID, N_CORE 값으로 노드 수를 정함
    # → 모델을 만들기 직전에 그 값들을 바꿔 주면 노드 수가 다른 v6.3이 만들어짐
    M.N_SURF = n_total // 5                         # 겉면 20%
    M.N_MID = n_total * 2 // 5                      # 중간 40%
    M.N_CORE = n_total - M.N_SURF - M.N_MID         # 핵심 나머지 (약 40%)
    return M.SphereFieldNet(steps=STEPS)            # 바뀐 노드 수로 v6.3 모델 생성


def pad(text, width):
    # 한글은 화면에서 영어 글자 두 칸을 차지해서, 칸 수를 직접 세어 오른쪽을 공백으로 채움 (표 줄 맞추기용)
    import unicodedata                                      # 글자가 넓은 글자(한글 등)인지 알려 주는 도구
    used = sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in text)   # 화면에서 차지하는 칸 수
    return text + ' ' * max(0, width - used)                # 모자란 만큼 공백 붙이기


def print_summary(results):
    # 이번에 돌린 모델들의 결과를 마지막에 표 하나로 모아서 보여 주고, 파일로도 저장
    base = results[0]                                       # 맨 처음 모델(MLP)을 비교 기준으로 씀
    lines = []                                              # 화면에 찍을 줄들을 모아 둘 목록
    bar = '=' * 112                                         # 구분선
    lines += [bar, ' 노드 수 늘리기 실험 결과 정리 (이번 실행)', bar]   # 제목
    lines.append(' ' + pad('모델', 24) + '| ' + pad('파라미터', 9) + '| ' + pad('연결 쌍', 11) + '| '
                 + pad('평균', 7) + '| ' + pad('범위', 14) + '| ' + pad('MLP와 차이', 11) + '| '
                 + pad('1개 학습 시간', 14) + '| 판정')     # 표 머리줄
    lines.append('-' * 112)
    for r in results:                                       # 모델 하나씩
        if r['accs'] is None:                               # 메모리 부족으로 못 돌린 모델이면
            lines.append(' ' + pad(r['name'], 24) + '| ' + pad(f'{r["params"]:,}', 9) + '| '
                         + pad(r['pairs'], 11) + '| GPU 메모리 부족으로 건너뜀')
            continue                                        # 다음 모델로
        diff = r['mean'] - base['mean']                     # 기준(MLP) 평균과의 차이
        if r is base:                                       # 기준 모델 자신이면
            verdict = '기준'
        elif r['min'] > base['max']:                        # 내 최저점이 기준 최고점보다 높으면 → 범위가 안 겹치게 이김
            verdict = '이김 (범위 안 겹침)'
        elif r['max'] < base['min']:                        # 내 최고점이 기준 최저점보다 낮으면 → 확실히 짐
            verdict = '짐 (범위 안 겹침)'
        else:                                               # 범위가 겹치면 → 우연일 수도 있어서 비김으로 봄
            verdict = '비김 (범위 겹침)'
        lines.append(' ' + pad(r['name'], 24)               # 모델 이름
                     + '| ' + pad(f'{r["params"]:,}', 9)    # 파라미터 수
                     + '| ' + pad(r['pairs'], 11)           # 연결 쌍 수 (구형만)
                     + '| ' + pad(f'{r["mean"]:.4f}', 7)    # 평균 정확도
                     + '| ' + pad(f'{r["min"]:.4f}~{r["max"]:.4f}', 14)   # 범위
                     + '| ' + pad(f'{diff:+.4f}', 11)       # 기준과 차이 (+면 더 좋음)
                     + '| ' + pad(f'{r["sec"] / 60:.1f}분', 14)   # 시드 하나 학습에 걸린 평균 시간
                     + '| ' + verdict)                      # 판정
    lines.append('-' * 112)
    lines.append(' 시드별: ' + ' / '.join(f'{r["name"]} ' + ' '.join(f'{a:.4f}' for a in r['accs'])
                                       for r in results if r['accs'] is not None))   # 시드별 정확도
    lines.append(' 연결 쌍 = 노드끼리 서로 신호를 주고받을 수 있는 짝의 수 (노드 수 x (노드 수 - 1)). 파라미터 없이 장으로 계산됨')
    lines.append(' 판정: 시드별 최저~최고 범위가 맨 위 MLP와 안 겹쳐야 "확실히" 이기거나 진 것')
    lines.append(' 볼 점: 노드가 늘 때 정확도가 계속 오르는지, 가장 큰 구가 같은 파라미터의 MLP를 이기는지')
    lines.append(bar)
    text = '\n'.join(lines)                                 # 줄들을 하나의 글로 합침
    print('\n' + text)                                      # 화면에 출력
    with open(SAVE_AS, 'w', encoding='utf-8') as f:         # 같은 내용을 파일로 저장
        f.write(text + '\n')
    print(f' → 이 표를 {SAVE_AS} 파일에도 저장했어요.')


def main():
    tf = transforms.ToTensor()                              # 이미지를 0~1 숫자로 바꾸는 변환
    data = getattr(datasets, M.DATASET)                     # v6.3 파일에 정해 둔 데이터셋 (MNIST)
    train = torch.utils.data.DataLoader(data('data', True, tf, download=True), batch_size=128, shuffle=True)   # 학습용
    test = torch.utils.data.DataLoader(data('data', False, tf, download=True), batch_size=1000)               # 시험용

    results = []                                            # 이번 실험 결과를 모아 두는 목록

    def compare(name, make_model, params_expected, pairs):
        # 같은 모델을 시드만 바꿔 여러 번 학습하고, 평균과 범위를 기록
        accs, secs = [], []                                 # 시드별 정확도, 걸린 시간
        p = params_expected                                 # 파라미터 수 (실제로 돌리면 실제 값으로 바뀜)
        for seed in SEEDS:                                  # 시드 하나씩
            torch.manual_seed(seed)                         # 무작위 출발점 고정
            model = None                                    # 모델 자리 (만들다 실패해도 지울 수 있게 미리 비워 둠)
            try:
                model = make_model()                        # 모델 만들기
                t0 = time.time()                            # 시작 시각
                p, acc = M.run(model, train, test)          # v6.3과 같은 방식으로 학습 + 평가
                secs.append(time.time() - t0)               # 걸린 시간 기록
            except torch.cuda.OutOfMemoryError:             # GPU 메모리가 모자라면
                print(f'  {name}: GPU 메모리 부족 → 이 모델은 건너뜀')
                model = None                                # 만들던 모델 버리기
                torch.cuda.empty_cache()                    # GPU 메모리 비우기
                results.append({'name': name, 'params': p, 'pairs': pairs, 'accs': None})   # 건너뛴 표시
                print()
                return                                      # 다음 모델로
            accs.append(acc)                                # 정확도 기록
            print(f'  {name} seed={seed}: {acc:.4f}  ({secs[-1] / 60:.1f}분)')
            del model                                       # 다 쓴 모델 지우기 (다음 모델을 위해 메모리 확보)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()                    # GPU 메모리 비우기
        mean = sum(accs) / len(accs)                        # 평균
        print(f'{name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f}\n')
        results.append({'name': name, 'params': p, 'pairs': pairs, 'accs': accs, 'mean': mean,
                        'min': min(accs), 'max': max(accs), 'sec': sum(secs) / len(secs)})   # 정리 표에 쓸 결과 저장

    # --- 1. 가장 큰 구와 파라미터 수를 맞춘 MLP (비교 기준이라 맨 먼저) ---
    biggest = max(NODE_COUNTS)                              # 가장 큰 노드 수 (2,560)
    target = sphere_params(biggest)                         # 그 구의 파라미터 수 (97,290)
    h = matching_mlp_width(target)                          # 파라미터가 가장 비슷해지는 MLP 숨은 노드 수
    print(f'가장 큰 구({biggest:,}개) 파라미터 {target:,}개 ↔ MLP h={h} 파라미터 {mlp_params(h):,}개\n')
    compare(f'MLP h={h}', lambda: M.small_mlp(h), mlp_params(h), '-')

    # --- 2. 노드 수를 바꾼 구형 v6.3들 ---
    for n in NODE_COUNTS:                                   # 작은 것부터 하나씩
        compare(f'구형 v6.3 노드 {n:,}개', lambda n=n: make_sphere(n), sphere_params(n), f'{n * (n - 1):,}')

    # --- 3. 참고: 이미 돌린 결과 ---
    print('참고 (이미 돌린 결과)')
    print('  구형 v6.3 노드 1,280개 퍼짐 4번 (48,650개) | 평균 0.9744 (범위 0.9722 ~ 0.9756)')
    print('  MLP h=61 (48,505개)                         | 평균 0.9683 (범위 0.9650 ~ 0.9712)')

    # --- 4. 이번 결과를 맨 마지막에 표로 정리 ---
    print_summary(results)


if __name__ == '__main__':
    main()
