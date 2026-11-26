# ============================================================
# 장(Field) 연결 신경망 v5.1 - 주석 버전
#
# v5 결과: 비상구 덕분에 Fashion-MNIST에서 회복했지만, 가정이 맞는 MNIST에서도
#          비상구를 크게 써서 정확도가 v4보다 조금 떨어짐
#          → 비상구가 "너무 쉬운 길"이라 장 가정으로 풀 수 있는 것도 비상구가 가져감
#
# v5.1에서 바뀐 점
#   1. 비상구에 벌점(비용)을 매김: 오차 = 원래 오차 + 람다 x (비상구 가중치 크기)²
#      → 장으로 풀 수 있는 건 장으로 풀고, 꼭 필요한 것만 비상구로 보내도록 압력을 줌
#      → 람다(λ) = "가정을 얼마나 믿을지" 조절하는 손잡이
#         λ = 0     : 벌점 없음 (v5와 같음)
#         λ가 크면  : 비상구가 거의 닫힘 (v4 K=4에 가까워짐)
#   2. 비상구 사용량을 "출력 기여도"로 다시 잼
#      → 가중치 크기 대신, 실제 시험 이미지를 넣었을 때 비상구 경로가 낸 출력 크기 / 장 경로가 낸 출력 크기
#      → 아무 일도 안 하는 가장자리 픽셀 가중치는 계산에서 저절로 빠짐 (그 픽셀 값이 0이라서)
#
# 실행 시간: λ 4개 x 시드 3개 x 데이터셋 2개 = 24번 학습 (CPU로 20~30분쯤 예상)
#           빨리 보고 싶으면 아래 SEEDS를 [0]으로 바꾸면 3분의 1로 줄어듦
# ============================================================

import math                          # 로그(log), 원주율(pi) 같은 수학 함수
import torch                         # PyTorch 본체: 행렬 계산 + 자동 미분(역전파)
import torch.nn as nn                # 신경망 부품들
import torch.nn.functional as F      # 손실 함수 같은 계산 함수들
from torchvision import datasets, transforms   # MNIST, Fashion-MNIST 데이터셋과 이미지 변환 도구

# --- 실험 설정 (여기 숫자만 바꾸면 됨) ---
LAMBDAS = [0.0, 0.001, 0.01, 0.1]    # 비상구 벌점 세기 후보. 0 = 벌점 없음
SEEDS   = [0, 1, 2]                  # 시드 목록. 빨리 보려면 [0]
DATASETS = ['MNIST', 'FashionMNIST'] # 돌릴 데이터셋


# ============================================================
# 1. 픽셀 좌표 (v4, v5와 같음)
# ============================================================
def pixel_coords():
    ys, xs = torch.meshgrid(torch.arange(28), torch.arange(28), indexing='ij')  # 28x28 격자의 행, 열 번호
    x = (xs.flatten().float() - 13.5) / 13.5     # 열 번호를 -1~1로
    y = (ys.flatten().float() - 13.5) / 13.5     # 행 번호를 -1~1로
    return torch.stack([x, y], dim=1)            # (784 x 2): 픽셀마다 (x, y)


# ============================================================
# 2. 이미지 위 장 연결 (v5와 같음)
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
# 3. 비상구가 달린 장 연결 층 (v5와 같고, 벌점 계산 함수만 추가)
# ============================================================
class FieldWithEscape(nn.Module):

    def __init__(self, n_hidden=256, k=4, rank=6):   # rank = 비상구 크기
        super().__init__()
        self.field = ImageField(n_hidden, k)         # 가정이 들어간 경로
        self.U = nn.Parameter(torch.randn(784, rank) / math.sqrt(784))   # 비상구 앞쪽 행렬
        self.V = nn.Parameter(torch.zeros(rank, n_hidden))               # 비상구 뒤쪽 행렬 (0으로 시작)
        self.bias = nn.Parameter(torch.zeros(n_hidden))                  # 편향

    def paths(self, x):                              # 두 경로의 출력을 따로 돌려줌 (기여도 측정용)
        return x @ self.field.weight(), (x @ self.U) @ self.V

    def forward(self, x):
        field_out, escape_out = self.paths(x)        # 장 경로, 비상구 경로
        return field_out + escape_out + self.bias    # 두 경로를 더함

    def escape_penalty(self):                        # v5.1 추가: 비상구 벌점
        return (self.U @ self.V).pow(2).sum()        # 비상구 가중치 (784 x 256)의 모든 칸을 제곱해서 더한 값


# ============================================================
# 4. 모델 (v5와 같음)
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
# 5. 학습하고 평가하는 함수 (벌점과 기여도 측정 추가)
# ============================================================
def run(model, train, test, lam, epochs=5, lr=3e-3, spread_start=3.0):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'   # GPU 있으면 GPU
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)      # 최적화기
    total_steps = epochs * len(train)            # 전체 학습 걸음 수
    step = 0
    for ep in range(epochs):
        model.train()                            # 학습 모드
        for x, y in train:
            model.set_spread(spread_start ** (1 - step / total_steps))   # 반경 배율 3 → 1로 점점
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x), y)  # 원래 오차
            if lam > 0:                          # 벌점이 있으면
                loss = loss + lam * model.l1.escape_penalty()   # v5.1 추가: 비상구를 쓴 만큼 오차에 벌점을 더함
            opt.zero_grad()                      # 지난 기울기 지우기
            loss.backward()                      # 역전파
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 기울기 자르기 (안정화)
            opt.step()                           # 경사하강
            step += 1

    model.eval()                                 # 평가 모드
    correct = 0
    field_size, escape_size = 0.0, 0.0           # 두 경로 출력 크기를 모을 변수
    with torch.no_grad():
        for x, y in test:
            x = x.to(dev)
            correct += (model(x).argmax(1).cpu() == y).sum().item()   # 맞힌 개수
            f_out, e_out = model.l1.paths(x.flatten(1))               # 1층의 두 경로 출력을 따로 계산
            field_size  += f_out.norm().item() ** 2                   # 장 경로 출력 크기(제곱) 누적
            escape_size += e_out.norm().item() ** 2                   # 비상구 경로 출력 크기(제곱) 누적
    contrib = math.sqrt(escape_size / field_size)  # 비상구 기여도 = 비상구 출력 크기 / 장 출력 크기
    return correct / len(test.dataset), contrib


# ============================================================
# 6. 실행 부분
# ============================================================
if __name__ == '__main__':
    tf = transforms.ToTensor()                   # 이미지를 숫자 텐서로
    summary = {}                                 # 마지막에 표로 정리할 결과 모음

    for name in DATASETS:                        # 데이터셋 차례로
        dataset = getattr(datasets, name)        # 이름으로 데이터셋 종류 고르기
        train = torch.utils.data.DataLoader(dataset('data', True, tf, download=True), batch_size=128, shuffle=True)
        test  = torch.utils.data.DataLoader(dataset('data', False, tf, download=True), batch_size=1000)

        print(f'===== {name} =====')
        for lam in LAMBDAS:                      # 벌점 세기 차례로
            accs, contribs = [], []
            for seed in SEEDS:
                torch.manual_seed(seed)          # 무작위 출발점 고정
                model = FieldModelV5(k=4, rank=6)
                acc, contrib = run(model, train, test, lam)
                accs.append(acc)
                contribs.append(contrib)
                print(f'  λ={lam:<6} seed={seed}: 정확도 {acc:.4f} | 비상구 기여도 {contrib:.2f}')
            summary[(name, lam)] = (sum(accs) / len(accs), min(accs), max(accs), sum(contribs) / len(contribs))
        print()

    # --- 마지막 요약 표 ---
    print('===== 요약 (시드 평균) =====')
    print('데이터셋        λ        정확도 평균   범위              비상구 기여도')
    for (name, lam), (mean, lo, hi, c) in summary.items():
        print(f'{name:<14} {lam:<8} {mean:.4f}       {lo:.4f} ~ {hi:.4f}   {c:.2f}')
    print('\n참고 (파라미터 약 1만 5천 개): MNIST - MLP h=19 0.9495, v4 K=8 0.9712 / '
          'Fashion - MLP h=19 0.8511, v4 K=8 0.8370')
