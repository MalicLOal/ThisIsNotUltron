# ============================================================
# 장(Field) 연결 신경망 v5 - 주석 버전
#
# 아이디어: "가정은 하되, 가정이 틀렸을 때 되돌아올 길은 열어 두자"
#
# v4의 문제: 은닉 노드는 무조건 "타원 덩어리 몇 개"로만 이미지를 볼 수 있음 (가정 = 벽)
#           → 숫자(MNIST)에선 크게 이겼지만, 옷 사진(Fashion-MNIST)에선 이점이 사라짐
#
# v5에서 바뀐 점: 장 가중치 옆에 "비상구 경로"를 붙임
#   최종 가중치 = 장 덩어리로 만든 가중치(v4 K=4) + 작은 자유 보정(저랭크)
#   - 자유 보정은 어떤 패턴이든 만들 수 있지만, 파라미터를 아끼려고
#     (784 x r) 행렬과 (r x 256) 행렬 두 개의 곱으로 작게 만듦 (LoRA와 같은 원리)
#   - 학습 시작 때 자유 보정은 정확히 0 → 처음엔 v4와 똑같이 장 가정만 믿고 출발
#   - 가정이 안 맞는 데이터라면 학습이 알아서 자유 보정 쪽을 키움
#   - 학습 후 자유 보정이 얼마나 컸는지 보면 "가정이 얼마나 안 맞았는지" 알 수 있음
#
# 실험 질문: 파라미터 약 1만 5천 개를 "덩어리를 늘리는 데" 쓰는 것(v4 K=8)과
#           "비상구를 붙이는 데" 쓰는 것(v5) 중 어느 쪽이 나은가?
#   v5 = v4 K=4 (8,970개) + 랭크 6 비상구 (6,240개) = 15,210개
#   비교 기준(이미 돌린 결과): MLP h=19 (15,115개), v4 K=8 (15,114개)
# ============================================================

import math                          # 로그(log), 원주율(pi) 같은 수학 함수
import torch                         # PyTorch 본체: 행렬 계산 + 자동 미분(역전파)
import torch.nn as nn                # 신경망 부품들
import torch.nn.functional as F      # 손실 함수 같은 계산 함수들
from torchvision import datasets, transforms   # MNIST, Fashion-MNIST 데이터셋과 이미지 변환 도구


# ============================================================
# 1. 픽셀 좌표 (v4와 같음)
# ============================================================
def pixel_coords():
    ys, xs = torch.meshgrid(torch.arange(28), torch.arange(28), indexing='ij')  # 28x28 격자의 행, 열 번호
    x = (xs.flatten().float() - 13.5) / 13.5     # 열 번호를 -1~1로
    y = (ys.flatten().float() - 13.5) / 13.5     # 행 번호를 -1~1로
    return torch.stack([x, y], dim=1)            # (784 x 2): 픽셀마다 (x, y)


# ============================================================
# 2. 이미지 위 장 연결 (v4와 같음, 가중치 계산만 담당)
# ============================================================
class ImageField(nn.Module):

    def __init__(self, n_hidden=256, k=4):       # n_hidden=은닉 노드 수, k=노드당 장 덩어리 수
        super().__init__()
        self.register_buffer('pix', pixel_coords())   # 픽셀 좌표 (학습 안 하는 고정값)
        self.center = nn.Parameter(torch.rand(n_hidden, k, 2) * 1.6 - 0.8)             # 덩어리 중심 (x, y)
        self.log_r  = nn.Parameter(math.log(0.2) + 0.2 * torch.randn(n_hidden, k, 2))  # 가로/세로 반경(log)
        self.angle  = nn.Parameter(torch.rand(n_hidden, k) * math.pi)                   # 회전 각도
        self.amp    = nn.Parameter(torch.randn(n_hidden, k) * 0.2 / math.sqrt(k))       # 세기 (+흥분 / -억제)
        self.spread = 1.0                        # 반경 배율 (학습 초반 크게, 점점 1로)

    def weight(self):                            # 픽셀 → 은닉 노드 연결 강도 표 (784 x n_hidden)
        log_r = self.log_r.clamp(math.log(0.03), math.log(1.0))   # 반경 범위 제한
        r2 = torch.exp(2 * log_r) * self.spread  # 반경 제곱 x 배율
        dx = self.pix[:, 0, None, None] - self.center[None, :, :, 0]   # x 방향 차이 (784 x n_hidden x k)
        dy = self.pix[:, 1, None, None] - self.center[None, :, :, 1]   # y 방향 차이
        cos, sin = torch.cos(self.angle), torch.sin(self.angle)        # 회전 각도의 cos, sin
        u =  cos * dx + sin * dy                 # 타원 긴 축 방향 거리
        v = -sin * dx + cos * dy                 # 타원 짧은 축 방향 거리
        g = torch.exp(-(u.pow(2) / (2 * r2[..., 0]) + v.pow(2) / (2 * r2[..., 1])))   # 회전 타원 가우시안
        return (g * self.amp).sum(-1)            # 덩어리 k개를 세기만큼 더함 → (784 x n_hidden)


# ============================================================
# 3. 비상구가 달린 장 연결 층 (v5 핵심)
# ============================================================
class FieldWithEscape(nn.Module):

    def __init__(self, n_hidden=256, k=4, rank=6):   # rank = 비상구 크기 (클수록 자유롭지만 파라미터 증가)
        super().__init__()
        self.field = ImageField(n_hidden, k)         # 가정이 들어간 경로 (v4와 같음)

        # 비상구 경로: (784 x rank) x (rank x n_hidden) = (784 x n_hidden) 크기의 자유로운 가중치
        self.U = nn.Parameter(torch.randn(784, rank) / math.sqrt(784))   # 앞쪽 행렬: 작은 무작위 값
        self.V = nn.Parameter(torch.zeros(rank, n_hidden))               # 뒤쪽 행렬: 0으로 시작 → 곱이 처음엔 정확히 0
        self.bias = nn.Parameter(torch.zeros(n_hidden))                  # 편향

    def forward(self, x):                            # x: (이미지 수 x 784)
        field_out  = x @ self.field.weight()         # 장 경로: 가정을 믿는 계산
        escape_out = (x @ self.U) @ self.V           # 비상구 경로: 784 → rank → 256 (작은 행렬 두 번이라 계산도 가벼움)
        return field_out + escape_out + self.bias    # 두 경로를 더함

    def escape_ratio(self):
        # 비상구가 얼마나 커졌는지: (비상구 가중치 크기) / (장 가중치 크기)
        # 0에 가까우면 "장 가정만으로 충분했다", 1 근처나 그 이상이면 "가정이 많이 빗나가서 비상구를 많이 썼다"
        with torch.no_grad():
            w_field  = self.field.weight()           # 장 가중치 (784 x 256)
            w_escape = self.U @ self.V               # 비상구 가중치 (784 x 256)
            return (w_escape.norm() / w_field.norm()).item()   # 전체 크기 비율 (norm = 숫자들의 전체 크기)


# ============================================================
# 4. 모델
# ============================================================
class FieldModelV5(nn.Module):
    def __init__(self, k=4, rank=6, n_hidden=256):
        super().__init__()
        self.l1 = FieldWithEscape(n_hidden, k, rank)  # 784 → 256 (장 + 비상구)
        self.l2 = nn.Linear(n_hidden, 10)             # 256 → 10 (일반 층)

    def set_spread(self, s):                          # 반경 배율 바꾸기
        self.l1.field.spread = s

    def forward(self, x):
        x = x.flatten(1)                              # 이미지를 784칸으로 펼침
        x = F.relu(self.l1(x))                        # 1층 + ReLU
        return self.l2(x)                             # 2층 → 10개 점수


# ============================================================
# 5. 학습하고 평가하는 함수 (v4와 같음)
# ============================================================
def run(model, train, test, epochs=5, lr=3e-3, spread_start=3.0):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'   # GPU 있으면 GPU
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)      # 최적화기
    total_steps = epochs * len(train)            # 전체 학습 걸음 수
    step = 0
    for ep in range(epochs):
        model.train()                            # 학습 모드
        for x, y in train:
            if hasattr(model, 'set_spread'):     # 장 모델이면 반경 배율 3 → 1로 점점
                model.set_spread(spread_start ** (1 - step / total_steps))
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x), y)  # 순전파 + 오차
            opt.zero_grad()                      # 지난 기울기 지우기
            loss.backward()                      # 역전파
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 기울기 자르기 (안정화)
            opt.step()                           # 경사하강
            step += 1
    model.eval()                                 # 평가 모드
    correct = 0
    with torch.no_grad():
        for x, y in test:
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()  # 맞힌 개수
    params = sum(p.numel() for p in model.parameters())   # 파라미터 수
    return params, correct / len(test.dataset)


# ============================================================
# 6. 실행 부분: MNIST와 Fashion-MNIST에서 v5를 시드 3개씩
# ============================================================
if __name__ == '__main__':
    tf = transforms.ToTensor()                   # 이미지를 숫자 텐서로

    # 이미 돌린 결과 (비교 기준으로 같이 출력)
    reference = {
        'MNIST':        {'MLP h=19 (15,115개)': 0.9495, 'v4 K=8 (15,114개)': 0.9712},
        'FashionMNIST': {'MLP h=19 (15,115개)': 0.8511, 'v4 K=8 (15,114개)': 0.8370},
    }

    for name in ['MNIST', 'FashionMNIST']:       # 두 데이터셋을 차례로
        dataset = getattr(datasets, name)        # 이름으로 데이터셋 종류를 골라옴 (datasets.MNIST 또는 datasets.FashionMNIST)
        train = torch.utils.data.DataLoader(dataset('data', True, tf, download=True), batch_size=128, shuffle=True)
        test  = torch.utils.data.DataLoader(dataset('data', False, tf, download=True), batch_size=1000)

        print(f'===== {name} =====')
        accs, ratios = [], []                    # 시드별 정확도, 비상구 비율
        for seed in [0, 1, 2]:
            torch.manual_seed(seed)              # 무작위 출발점 고정
            model = FieldModelV5(k=4, rank=6)    # v4 K=4 + 랭크 6 비상구
            params, acc = run(model, train, test)
            ratio = model.l1.escape_ratio()      # 비상구를 얼마나 썼나
            accs.append(acc)
            ratios.append(ratio)
            print(f'  v5 seed={seed}: 정확도 {acc:.4f} | 비상구 비율 {ratio:.2f}')

        mean = sum(accs) / len(accs)             # 정확도 평균
        print(f'v5 (파라미터 {params}) | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f} '
              f'| 비상구 비율 평균 {sum(ratios) / len(ratios):.2f}')
        for k_, v_ in reference[name].items():   # 비교 기준 출력
            print(f'  참고: {k_} 평균 {v_:.4f}')
        print()
