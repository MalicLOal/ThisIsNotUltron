# ============================================================
# CIFAR-10 실험: 컬러 사진에서도 구가 같은 크기 CNN을 이기는지
#
# CIFAR-10 = 32x32 컬러 사진 6만 장 (비행기, 자동차, 새, 고양이, 사슴, 개, 개구리, 말, 배, 트럭)
# MNIST·Fashion보다 훨씬 어려운 문제라서, 진짜 실력 차이가 보이는 첫 시험이에요.
#
# 구를 컬러 사진에 맞게 바꾼 점 (표현 차원은 1 그대로)
#   1. 눈이 보는 판을 28x28에서 32x32로 넓힘
#   2. 노드마다 "색 가중치" 3개(빨강, 초록, 파랑)를 추가로 배움
#      → 노드가 "빨간 줄무늬"나 "파랑은 밝고 노랑은 어두운 곳" 같은 색 경계도 볼 수 있음
#      → 노드당 숫자 3개만 늘어남 (1,280개 구 기준 3,840개)
#
# 비교 (20바퀴, 코사인, 시드 3개)
#   A. 늘리기 없음: 강한 CNN vs 컬러 구 (약 4.7만급, 약 1.2만급) + 흑백 구(색 가중치 효과 확인용)
#   B. 늘리기 있음 (좌우 뒤집기 + ±2칸 이동): 강한 CNN vs 컬러 구 (두 크기)
#   CNN은 파라미터 수를 구와 거의 같게 맞춤
#
# 실행: 저장소 폴더 안에서  python run_cifar10.py
# 결과: result_cifar10.txt, progress_log.txt
# 처음 실행할 때 CIFAR-10 데이터(약 170MB)를 data/ 폴더에 자동으로 받아요.
# 예상 시간: 자취방 GPU 약 1시간
# ============================================================

import math                          # 코사인, 로그, 원주율
import time                          # 시간 재기
import traceback                     # 오류 내용 출력
import torch                         # PyTorch 본체
import torch.nn as nn                # 신경망 부품
import torch.nn.functional as F      # 오차 계산, 패딩
try:                                 # 저장소 폴더가 아닌 곳에서 실행했는지 확인
    from test_v6_3_efficiency import save_progress as _check
except ImportError:
    raise SystemExit('\n[안내] 예전 버전 파일을 불러왔어요. 저장소 폴더에서 실행하세요:\n'
                     '  cd ~\\ThisIsNotUltron\n  git pull\n  python run_cifar10.py\n')
from torchvision import datasets, transforms   # CIFAR-10 데이터 받기
import field_net_v6_6 as V6          # v6.6 구 (지금 모델)
from run_overnight2 import set_nodes, SMOKE   # 노드 수 바꾸기, 점검 모드
from test_v6_3_efficiency import table, save_progress   # 정리 표, 진행 기록

SEEDS = [0, 1, 2]                    # 시드 3개
EPOCHS = 20                          # 학습 바퀴 수
SHIFT = 2                            # 늘리기: 최대 몇 칸까지 옮길지
SIZE = 32                            # 사진 한 변 크기
SAVE_AS = 'result_cifar10.txt'       # 결과 파일
MEAN = torch.tensor([0.4914, 0.4822, 0.4465])   # CIFAR-10 색별 평균 밝기 (빼서 0 근처로 맞춤)
if SMOKE:                            # 코드 점검 모드 (OVERNIGHT_SMOKE=1)
    SEEDS, EPOCHS = [0], 1


# ============================================================
# 데이터
# ============================================================
def get_cifar():
    # CIFAR-10 학습용/시험용 묶음 (점검 모드면 작은 가짜 데이터)
    if SMOKE:
        g = torch.Generator().manual_seed(0)                 # 가짜 데이터도 항상 같게
        x = torch.rand(256, 3, SIZE, SIZE, generator=g) - 0.5   # 가짜 컬러 사진 256장
        y = torch.randint(0, 10, (256,), generator=g)        # 가짜 정답
        ds = torch.utils.data.TensorDataset(x, y)            # 사진과 정답 묶기
        return (torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True),
                torch.utils.data.DataLoader(ds, batch_size=128))
    tf = transforms.Compose([transforms.ToTensor(),          # 사진을 0~1 숫자로
                             transforms.Normalize(MEAN.tolist(), [1.0, 1.0, 1.0])])   # 색별 평균만 빼기 (-0.5~0.5 근처)
    train = datasets.CIFAR10('data', True, tf, download=True)    # 학습용 5만 장
    test = datasets.CIFAR10('data', False, tf, download=True)    # 시험용 1만 장
    return (torch.utils.data.DataLoader(train, batch_size=128, shuffle=True),
            torch.utils.data.DataLoader(test, batch_size=1000))


def augment(x):
    # 늘리기: 사진마다 절반 확률로 좌우 뒤집기 + 상하좌우 0~SHIFT칸 무작위 이동
    b = x.shape[0]
    flip = torch.rand(b, device=x.device) < 0.5              # 뒤집을 사진 고르기
    x = torch.where(flip[:, None, None, None], x.flip(3), x) # 고른 사진만 좌우 뒤집기
    padded = F.pad(x, (SHIFT, SHIFT, SHIFT, SHIFT))          # 사방에 SHIFT칸 테두리 (0 = 평균 색)
    dx = torch.randint(0, 2 * SHIFT + 1, (b,), device=x.device)   # 사진마다 가로 시작 위치
    dy = torch.randint(0, 2 * SHIFT + 1, (b,), device=x.device)   # 사진마다 세로 시작 위치
    ar = torch.arange(SIZE, device=x.device)                 # 0~31
    rows = (dy[:, None] + ar[None])[:, None, :, None]        # 잘라낼 세로 칸 번호 (사진 x 1 x 32 x 1)
    cols = (dx[:, None] + ar[None])[:, None, None, :]        # 잘라낼 가로 칸 번호 (사진 x 1 x 1 x 32)
    ib = torch.arange(b, device=x.device)[:, None, None, None]   # 사진 번호
    ic = torch.arange(3, device=x.device)[None, :, None, None]   # 색 번호
    return padded[ib, ic, rows, cols]                        # 32x32로 잘라 내기 (사진 x 3 x 32 x 32)


# ============================================================
# 모델
# ============================================================
class ColorSphere(V6.SphereFieldNet):
    # v6.6 구를 32x32 컬러 사진용으로 바꾼 것. color=False면 흑백으로 바꿔서 봄 (비교용)

    def __init__(self, color=True, freq0=3.0):
        super().__init__()                                   # v6.6 그대로 만들기 (노드 수는 set_nodes로 정함)
        self.color = color                                   # 색 가중치 사용 여부
        n = self.n                                           # 노드 수
        ys, xs = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing='ij')   # 32x32 격자
        half = (SIZE - 1) / 2                                # 15.5 (가운데)
        self.pix = torch.stack([(xs.flatten().float() - half) / half,   # 픽셀 x 좌표 (-1~1)
                                (ys.flatten().float() - half) / half], dim=1)   # 픽셀 y 좌표 (-1~1) → (1024 x 2)
        with torch.no_grad():
            self.eye_freq.fill_(math.log(freq0))             # 줄무늬 촘촘함 시작값 3 (지난 실험에서 가장 좋았던 값)
            self.eye_phase.uniform_(0, 2 * math.pi)          # 물결 시작 위치를 노드마다 무작위로
        if color:                                            # 색 가중치: 처음엔 세 색을 거의 똑같이 보다가(밝기) 학습으로 바뀜
            self.rgb = nn.Parameter(torch.full((n, 3), 1 / 3) + 0.3 * torch.randn(n, 3))

    def eye_weight(self):
        g = super().eye_weight()                             # 픽셀 1,024개 → 노드 입력 세기 (1024 x n)
        if not self.color:
            return g                                         # 흑백이면 그대로
        return torch.cat([g * self.rgb[:, c] for c in range(3)], 0)   # 빨강/초록/파랑 판마다 색 가중치 곱해서 이어 붙임 (3072 x n)

    def forward(self, x, record=False):
        if not self.color:
            x = x.mean(1, keepdim=True)                      # 흑백: 세 색 평균 = 밝기
        return super().forward(x, record)                    # 나머지는 v6.6 그대로 (사진을 한 줄로 펴서 눈에 넣음)


def strong_cnn(c1, c2, hidden):
    # 기본 기법을 모두 넣은 컬러 CNN: 합성곱 → 배치 정규화 → ReLU → 풀링, 두 번 + 드롭아웃
    return nn.Sequential(
        nn.Conv2d(3, c1, 3), nn.BatchNorm2d(c1), nn.ReLU(), nn.MaxPool2d(2),   # 32 → 30 → 15
        nn.Conv2d(c1, c2, 3), nn.BatchNorm2d(c2), nn.ReLU(), nn.MaxPool2d(2),  # 15 → 13 → 6
        nn.Flatten(),                                        # c2 x 6 x 6 개로 펼침
        nn.Dropout(0.2),                                     # 드롭아웃 20%
        nn.Linear(c2 * 36, hidden), nn.ReLU(),               # 은닉층
        nn.Dropout(0.2),                                     # 드롭아웃 20%
        nn.Linear(hidden, 10))                               # 답 10개


def count(m):
    # 파라미터 수 세기
    return sum(p.numel() for p in m.parameters())


def matched_cnn(target, c1, c2):
    # 은닉층 크기를 바꿔 가며 파라미터 수가 target에 가장 가까운 CNN 설정 찾기
    best = min(range(4, 400), key=lambda h: abs(count(strong_cnn(c1, c2, h)) - target))
    return best


def sphere(nodes, color=True):
    # 노드 수를 정해서 구 만들기 (set_nodes는 만들기 직전에만 바꾸고 바로 되돌림)
    def make():
        set_nodes(nodes)
        try:
            return ColorSphere(color=color)
        finally:
            set_nodes(1280)
    return make


# ============================================================
# 학습과 비교
# ============================================================
def train_eval(model, train, test, epochs, aug, lr=3e-3):
    # 학습(코사인 학습률, aug=True면 늘리기) + 평가
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    total, step = epochs * len(train), 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for i, (x, y) in enumerate(train):
            x, y = x.to(dev), y.to(dev)
            if aug:
                x = augment(x)                               # 매번 새로 뒤집기·이동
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
    model.eval()                                             # 평가 모드
    correct = 0
    with torch.no_grad():
        for x, y in test:                                    # 시험 사진은 그대로
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
    return count(model), correct / len(test.dataset), time.time() - t0


def compare(results, name, make_model, train, test, aug):
    # 시드별로 학습하고 결과 정리
    accs, secs, p = [], [], 0
    for seed in SEEDS:
        torch.manual_seed(seed)
        try:
            p, acc, sec = train_eval(make_model(), train, test, EPOCHS, aug)
        except Exception:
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
    save_progress(f'CIFAR-10 {name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f}')


def verdict(a, b):
    # 범위가 안 겹치게 높으면 이김, 낮으면 짐, 겹치면 비김
    if not a or not b or a['accs'] is None or b['accs'] is None:
        return '결과 없음'
    return '이김' if a['min'] > b['max'] else ('짐' if a['max'] < b['min'] else '비김')


if __name__ == '__main__':
    t_all = time.time()
    # --- CNN 크기를 구와 같게 맞추기 ---
    big = count(sphere(1280)())                              # 컬러 구 1,280개 파라미터 수
    small = count(sphere(320)())                             # 컬러 구 320개 파라미터 수
    h_big, h_small = matched_cnn(big, 8, 16), matched_cnn(small, 4, 8)   # 맞는 은닉층 크기
    cnn_big = lambda: strong_cnn(8, 16, h_big)               # 큰 CNN
    cnn_small = lambda: strong_cnn(4, 8, h_small)            # 작은 CNN
    print(f'파라미터: 구 1,280개 {big:,} / CNN {count(cnn_big()):,} | 구 320개 {small:,} / CNN {count(cnn_small()):,}')
    names = {'cb': f'강한 CNN ({count(cnn_big()) / 1e4:.1f}만)', 'sb': '컬러 구 1,280개',
             'cs': f'강한 CNN ({count(cnn_small()) / 1e4:.1f}만)', 'ss': '컬러 구 320개', 'gb': '흑백 구 1,280개'}

    tables, verdicts = [], []
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(f'##### CIFAR-10 실험 시작: {time.strftime("%Y-%m-%d %H:%M")} {"(점검 모드)" if SMOKE else ""}\n\n')
    train, test = get_cifar()
    for aug in [False, True]:                                # A. 늘리기 없음 → B. 늘리기 있음
        tag = '늘리기 있음 (좌우 뒤집기 + ±2칸 이동)' if aug else '늘리기 없음'
        res = []
        compare(res, names['cb'], cnn_big, train, test, aug)
        compare(res, names['sb'], sphere(1280), train, test, aug)
        compare(res, names['cs'], cnn_small, train, test, aug)
        compare(res, names['ss'], sphere(320), train, test, aug)
        if not aug:                                          # 색 가중치 효과 확인은 늘리기 없음에서만
            compare(res, names['gb'], sphere(1280, color=False), train, test, aug)
        t = table(f'CIFAR-10, {tag}, {EPOCHS}바퀴, 코사인, 시드 {len(SEEDS)}개', res, names['cb'],
                  ['강한 CNN = 배치 정규화 + 드롭아웃 20%, 은닉층 크기를 바꿔 파라미터 수를 구와 맞춤',
                   '컬러 구 = v6.6 + 줄무늬 눈(시작 3) + 노드마다 색 가중치 3개 / 흑백 구 = 색 가중치 없이 밝기만 봄',
                   '사진은 색별 평균만 빼서 넣음 (모든 모델 같음)'])
        tables.append(t)
        print('\n' + t + '\n')
        with open(SAVE_AS, 'a', encoding='utf-8') as f:
            f.write(t + '\n\n')
        r = {x['name']: x for x in res}
        verdicts.append(f'{tag} / 큰 쪽: 컬러 구 vs 강한 CNN = {verdict(r.get(names["sb"]), r.get(names["cb"]))}')
        verdicts.append(f'{tag} / 작은 쪽: 컬러 구 vs 강한 CNN = {verdict(r.get(names["ss"]), r.get(names["cs"]))}')
        if not aug:
            verdicts.append(f'{tag} / 색 가중치 효과: 컬러 구 vs 흑백 구 = {verdict(r.get(names["sb"]), r.get(names["gb"]))}')
    judge = '\n'.join(['=' * 80, ' 판정 요약', '=' * 80] + [' ' + v for v in verdicts] + ['=' * 80])
    total = (time.time() - t_all) / 60
    with open(SAVE_AS, 'a', encoding='utf-8') as f:
        f.write(judge + f'\n\n##### 끝: {time.strftime("%Y-%m-%d %H:%M")} (총 {total:.0f}분)\n\n')
    print('\n\n' + '#' * 80 + '\n 이번 실행 결과 전체 요약\n' + '#' * 80)   # 맨 끝: 이번 실행의 표 전부
    for t in tables:
        print('\n' + t)
    print('\n' + judge + f'\n\n모든 실험 끝 ({total:.0f}분). 결과는 {SAVE_AS}에 있어요.')
