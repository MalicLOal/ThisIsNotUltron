# ============================================================
# 강한 CNN과의 정면 승부
#
# 지금까지 비교한 "작은 CNN"은 기본 기법을 뺀 약한 상대였어요.
# 이번에는 CNN을 실제로 쓸 때 기본으로 넣는 기법을 다 넣은 같은 크기의 CNN과 붙어요.
#   - 배치 정규화: 층마다 값의 크기를 맞춰 학습을 안정시킴
#   - 드롭아웃    : 학습 중 일부 연결을 일부러 꺼서 외워 버리는 걸 막음
#   - 이동 늘리기 : 학습 이미지를 매번 상하좌우로 최대 2칸 무작위로 옮겨서 보여 줌 (공정하게 구에도 똑같이 적용)
#
# 비교: 약 4.3만 개끼리, 약 1.1만 개끼리 / MNIST와 Fashion / 20바퀴, 코사인, 시드 3개
# 실행: 저장소 폴더 안에서  python run_strong_cnn.py
# 결과: result_strong_cnn.txt, progress_log.txt
# 예상 시간: 자취방 GPU 약 50분
# ============================================================

import os                            # 파일 확인
import math                          # 코사인
import time                          # 시간 재기
import traceback                     # 오류 내용 출력
import torch                         # PyTorch 본체
import torch.nn as nn                # 신경망 부품
import torch.nn.functional as F      # 오차 계산, 패딩
try:                                 # 저장소 폴더가 아닌 곳에서 실행했는지 확인
    from test_v6_3_efficiency import save_progress as _check
except ImportError:
    raise SystemExit('\n[안내] 예전 버전 파일을 불러왔어요. 저장소 폴더에서 실행하세요:\n'
                     '  cd ~\\ThisIsNotUltron\n  git pull\n  python run_strong_cnn.py\n')
from run_overnight2 import gabor_net, get_data, set_nodes, SMOKE   # 줄무늬 눈 구, 데이터, 노드 수, 점검 모드
from test_v6_3_efficiency import table, save_progress   # 정리 표, 진행 기록

SEEDS = [0, 1, 2]                    # 시드 3개
EPOCHS = 20                          # 학습 바퀴 수
SHIFT = 2                            # 이동 늘리기: 최대 몇 칸까지 옮길지
SAVE_AS = 'result_strong_cnn.txt'    # 결과 파일
if SMOKE:                            # 코드 점검 모드 (OVERNIGHT_SMOKE=1)
    SEEDS, EPOCHS = [0], 1


def strong_cnn(c1, c2, hidden):
    # 기본 기법을 모두 넣은 CNN: 합성곱 → 배치 정규화 → ReLU → 풀링, 두 번 + 드롭아웃
    return nn.Sequential(
        nn.Conv2d(1, c1, 3), nn.BatchNorm2d(c1), nn.ReLU(), nn.MaxPool2d(2),   # 28 → 26 → 13
        nn.Conv2d(c1, c2, 3), nn.BatchNorm2d(c2), nn.ReLU(), nn.MaxPool2d(2),  # 13 → 11 → 5
        nn.Flatten(),                                        # c2 x 5 x 5 개로 펼침
        nn.Dropout(0.2),                                     # 드롭아웃 20%
        nn.Linear(c2 * 25, hidden), nn.ReLU(),               # 은닉층
        nn.Dropout(0.2),                                     # 드롭아웃 20%
        nn.Linear(hidden, 10))                               # 답 10개


def random_shift(x):
    # 이미지마다 상하좌우로 0~SHIFT칸 무작위 이동 (가장자리는 검은색으로 채움)
    b = x.shape[0]
    padded = F.pad(x, (SHIFT, SHIFT, SHIFT, SHIFT))          # 사방에 SHIFT칸 검은 테두리
    dx = torch.randint(0, 2 * SHIFT + 1, (b,), device=x.device)   # 이미지마다 가로 시작 위치
    dy = torch.randint(0, 2 * SHIFT + 1, (b,), device=x.device)   # 이미지마다 세로 시작 위치
    rows = (dy[:, None] + torch.arange(28, device=x.device)[None])   # 잘라낼 세로 칸 번호들 (이미지 수 x 28)
    cols = (dx[:, None] + torch.arange(28, device=x.device)[None])   # 잘라낼 가로 칸 번호들
    idx_b = torch.arange(b, device=x.device)[:, None, None]  # 이미지 번호
    return padded[idx_b, 0, rows[:, :, None], cols[:, None, :]][:, None]   # 28x28로 잘라 내기


def train_eval(model, train, test, epochs, lr=3e-3):
    # 학습(이동 늘리기 + 코사인 학습률) + 평가
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    total, step = epochs * len(train), 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for i, (x, y) in enumerate(train):
            x, y = random_shift(x.to(dev)), y.to(dev)        # 매번 새로 무작위 이동
            for g in opt.param_groups:                       # 코사인 학습률
                g['lr'] = lr * 0.5 * (1 + math.cos(math.pi * step / total))
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if i % 200 == 0:
                print(f'    epoch {ep + 1} batch {i}/{len(train)} loss {loss.item():.3f}')
    model.eval()                                             # 평가 모드 (드롭아웃 끔, 배치 정규화는 저장된 값 사용)
    correct = 0
    with torch.no_grad():
        for x, y in test:                                    # 시험 이미지는 옮기지 않음
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
    return sum(p.numel() for p in model.parameters()), correct / len(test.dataset), time.time() - t0


def compare(results, name, make_model, train, test, nodes=1280):
    # 시드별로 학습하고 결과 정리
    accs, secs, p = [], [], 0
    for seed in SEEDS:
        torch.manual_seed(seed)
        set_nodes(nodes)
        try:
            model = make_model()
            set_nodes(1280)
            p, acc, sec = train_eval(model, train, test, EPOCHS)
        except Exception:
            set_nodes(1280)
            print(f'  {name} seed={seed}: 오류 → 건너뜀')
            traceback.print_exc()
            results.append({'name': name, 'params': p, 'accs': None})
            return
        accs.append(acc)
        secs.append(sec)
        print(f'  {name} seed={seed}: {acc:.4f}  ({sec / 60:.1f}분)')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    mean = sum(accs) / len(accs)
    results.append({'name': name, 'params': p, 'accs': accs, 'mean': mean,
                    'min': min(accs), 'max': max(accs), 'sec': sum(secs) / len(secs)})
    save_progress(f'{name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f}')


def verdict(a, b):
    # 범위가 안 겹치게 높으면 이김, 낮으면 짐, 겹치면 비김
    if not a or not b or a['accs'] is None or b['accs'] is None:
        return '결과 없음'
    return '이김' if a['min'] > b['max'] else ('짐' if a['max'] < b['min'] else '비김')


if __name__ == '__main__':
    t_all = time.time()
    tables, verdicts = [], []
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(f'##### 강한 CNN 정면 승부 시작: {time.strftime("%Y-%m-%d %H:%M")} {"(점검 모드)" if SMOKE else ""}\n\n')
    for ds in ['FashionMNIST', 'MNIST']:
        train, test = get_data(ds)
        res = []
        compare(res, '강한 CNN (4.2만)', lambda: strong_cnn(8, 16, 100), train, test)
        compare(res, '구 1,280개: 줄무늬 눈', gabor_net(3.0), train, test, nodes=1280)
        compare(res, '강한 CNN (1.1만)', lambda: strong_cnn(4, 8, 50), train, test)
        compare(res, '구 320개: 줄무늬 눈', gabor_net(3.0), train, test, nodes=320)
        t = table(f'강한 CNN 정면 승부 ({ds}, {EPOCHS}바퀴, 코사인, 이동 늘리기 ±{SHIFT}칸, 시드 {len(SEEDS)}개)', res,
                  '강한 CNN (4.2만)',
                  ['강한 CNN = 배치 정규화 + 드롭아웃 20% / 모든 모델에 학습 중 이동 늘리기 적용 (시험 이미지는 그대로)',
                   '참고 (3탄, 이동 늘리기 없음): 작은 CNN 4.2만 Fashion 0.9054 / MNIST 0.9910, 구 1,280개 0.9137 / 0.9906, '
                   '작은 CNN 1.1만 0.8824 / 0.9873, 구 320개 0.8994 / 0.9889'])
        tables.append(t)
        print('\n' + t + '\n')
        with open(SAVE_AS, 'a', encoding='utf-8') as f:
            f.write(t + '\n\n')
        r = {x['name']: x for x in res}
        verdicts.append(f'{ds} 4.3만급: 구 vs 강한 CNN = {verdict(r.get("구 1,280개: 줄무늬 눈"), r.get("강한 CNN (4.2만)"))}')
        verdicts.append(f'{ds} 1.1만급: 구 vs 강한 CNN = {verdict(r.get("구 320개: 줄무늬 눈"), r.get("강한 CNN (1.1만)"))}')
    judge = '\n'.join(['=' * 80, ' 판정 요약', '=' * 80] + [' ' + v for v in verdicts] + ['=' * 80])
    total = (time.time() - t_all) / 60
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(judge + f'\n\n##### 끝: {time.strftime("%Y-%m-%d %H:%M")} (총 {total:.0f}분)\n\n')
    print('\n\n' + '#' * 80 + '\n 이번 실행 결과 전체 요약\n' + '#' * 80)   # 맨 끝: 이번 실행의 표 전부
    for t in tables:
        print('\n' + t)
    print('\n' + judge + f'\n\n모든 실험 끝 ({total:.0f}분). 결과는 {SAVE_AS}에 있어요.')
