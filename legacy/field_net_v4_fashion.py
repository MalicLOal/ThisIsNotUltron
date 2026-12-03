# ============================================================
# 장(Field) 연결 신경망 v4 - 주석 버전
#
# v3까지의 문제: 입력 노드(픽셀)의 위치를 무작위로 시작해서 학습으로 찾게 함
#               → "옆 픽셀끼리 가깝다"는 가장 확실한 공간 정보를 버리고 있었음
#
# v4에서 바뀐 점
#   1. 픽셀 784개의 위치를 실제 이미지 좌표 (x, y)로 고정 (학습 안 함, 파라미터 0개)
#   2. 은닉 노드 하나 = 이미지 위에 놓인 "장 덩어리" K개의 묶음
#      - 덩어리마다: 중심(x, y), 가로/세로 반경, 회전 각도, 세기(+면 흥분, -면 억제)
#      - 덩어리가 회전된 타원이라 비스듬한 획(/, \)도 잡을 수 있음
#      - 픽셀이 + 덩어리 안에 있으면 +, - 덩어리 안에 있으면 - 연결 (망막 세포의 수용 영역과 같은 원리)
#   3. 출력층(256 → 10)은 일반 층 사용
#      - 숫자 0~9에는 "위치"라는 의미가 없어서, 장 방식이 오히려 파라미터가 더 듦
#   4. 학습 안정화 (v3 d=8 시드 2에서 학습이 망가진 문제 대응)
#      - 기울기 자르기: 한 번에 너무 크게 바뀌지 않게 상한을 둠
#      - 반경 범위 제한: 반경이 너무 작아지거나 커지지 않게 묶음
#   5. 학습이 끝나면 은닉 노드들이 이미지에서 무엇을 보는지 그림 파일로 저장
#
# 실험: 파라미터 수를 맞춘 작은 MLP와 시드 3개씩 비교
#   장 v4 K=4 (8,970개)   vs  MLP h=11 (8,755개)
#   장 v4 K=8 (15,114개)  vs  MLP h=19 (15,115개)
# ============================================================

import math                          # 로그(log), 원주율(pi) 같은 수학 함수
import torch                         # PyTorch 본체: 행렬 계산 + 자동 미분(역전파)
import torch.nn as nn                # 신경망 부품들
import torch.nn.functional as F      # 손실 함수 같은 계산 함수들
from torchvision import datasets, transforms   # MNIST 데이터셋과 이미지 변환 도구
from torchvision.utils import save_image       # 텐서를 그림 파일로 저장하는 도구


# ============================================================
# 1. 픽셀 좌표 만들기 (고정값, 학습 안 함)
# ============================================================
def pixel_coords():
    ys, xs = torch.meshgrid(torch.arange(28), torch.arange(28), indexing='ij')  # 28x28 격자의 행 번호, 열 번호
    x = (xs.flatten().float() - 13.5) / 13.5     # 열 번호 0~27을 -1~1 범위로 바꿈
    y = (ys.flatten().float() - 13.5) / 13.5     # 행 번호 0~27을 -1~1 범위로 바꿈
    return torch.stack([x, y], dim=1)            # (784 x 2): 픽셀마다 (x, y)


# ============================================================
# 2. 이미지 위 장 연결 층 (픽셀 → 은닉 노드)
# ============================================================
class ImageFieldLayer(nn.Module):

    def __init__(self, n_hidden=256, k=4):       # n_hidden=은닉 노드 수, k=은닉 노드 하나당 장 덩어리 수
        super().__init__()                       # PyTorch 부품 초기화 관용구
        self.register_buffer('pix', pixel_coords())   # 픽셀 좌표를 모델에 붙여 둠 (buffer = 학습 안 하는 값)

        self.center = nn.Parameter(torch.rand(n_hidden, k, 2) * 1.6 - 0.8)        # 덩어리 중심 (x, y), 이미지 안쪽에 고르게
        self.log_r  = nn.Parameter(math.log(0.2) + 0.2 * torch.randn(n_hidden, k, 2))  # 가로/세로 반경(log). 0.2 ≈ 픽셀 3칸
        self.angle  = nn.Parameter(torch.rand(n_hidden, k) * math.pi)            # 회전 각도 (0 ~ 180도)
        self.amp    = nn.Parameter(torch.randn(n_hidden, k) * 0.2 / math.sqrt(k))  # 세기 (+흥분 / -억제), 부호도 학습
        self.bias   = nn.Parameter(torch.zeros(n_hidden))                         # 은닉 노드마다 편향

        self.spread = 1.0                        # 반경 배율 (학습 초반 크게, 점점 1로. 학습되는 값 아님)

    def weight(self):                            # 픽셀 → 은닉 노드 연결 강도 표 (784 x n_hidden) 계산
        log_r = self.log_r.clamp(math.log(0.03), math.log(1.0))   # 반경 범위 제한: 픽셀 반 칸 ~ 이미지 절반
        r2 = torch.exp(2 * log_r) * self.spread  # 반경 제곱 x 배율: (n_hidden x k x 2)

        # 모든 (픽셀, 은닉 노드, 덩어리) 조합에 대해 픽셀과 덩어리 중심의 차이를 구함
        dx = self.pix[:, 0, None, None] - self.center[None, :, :, 0]   # x 방향 차이: (784 x n_hidden x k)
        dy = self.pix[:, 1, None, None] - self.center[None, :, :, 1]   # y 방향 차이: (784 x n_hidden x k)

        # 덩어리의 회전 각도만큼 좌표를 돌림 → 타원의 긴 축 방향(u)과 짧은 축 방향(v)으로 바꿈
        cos, sin = torch.cos(self.angle), torch.sin(self.angle)        # (n_hidden x k)
        u =  cos * dx + sin * dy                 # 긴 축 방향 거리
        v = -sin * dx + cos * dy                 # 짧은 축 방향 거리

        # 회전된 타원형 가우시안: 덩어리 중심에 가까울수록 1, 멀수록 0
        g = torch.exp(-(u.pow(2) / (2 * r2[..., 0]) + v.pow(2) / (2 * r2[..., 1])))   # (784 x n_hidden x k)

        return (g * self.amp).sum(-1)            # 덩어리 k개의 영향을 세기만큼 더함 → (784 x n_hidden)

    def forward(self, x):                        # x: (이미지 수 x 784)
        return x @ self.weight() + self.bias     # 행렬곱 + 편향


# ============================================================
# 3. 모델 만들기
# ============================================================
class FieldModelV4(nn.Module):
    def __init__(self, k=4, n_hidden=256):
        super().__init__()
        self.l1 = ImageFieldLayer(n_hidden, k)   # 이미지 위 장 연결: 784 → 256
        self.l2 = nn.Linear(n_hidden, 10)        # 일반 층: 256 → 10 (숫자 0~9 점수)

    def set_spread(self, s):                     # 반경 배율 바꾸기
        self.l1.spread = s

    def forward(self, x):
        x = x.flatten(1)                         # 28x28 이미지를 784칸으로 펼침
        x = F.relu(self.l1(x))                   # 1층 + ReLU
        return self.l2(x)                        # 2층 → 10개 점수

def small_mlp(h):                                # 비교용 작은 MLP. h = 은닉 뉴런 수
    return nn.Sequential(nn.Flatten(), nn.Linear(784, h), nn.ReLU(), nn.Linear(h, 10))


# ============================================================
# 4. 학습하고 평가하는 함수
# ============================================================
def run(model, train, test, epochs=5, lr=3e-3, spread_start=3.0):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'   # GPU 있으면 GPU
    model.to(dev)                                # 모델을 그 장치로
    opt = torch.optim.Adam(model.parameters(), lr=lr)      # 최적화기
    total_steps = epochs * len(train)            # 전체 학습 걸음 수
    step = 0                                     # 지금까지 걸음 수
    for ep in range(epochs):
        model.train()                            # 학습 모드
        for x, y in train:                       # 128장씩
            if hasattr(model, 'set_spread'):     # 장 모델일 때만 반경 배율 조절
                model.set_spread(spread_start ** (1 - step / total_steps))   # 3 → 1로 점점
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x), y)  # 순전파 + 오차
            opt.zero_grad()                      # 지난 기울기 지우기
            loss.backward()                      # 역전파
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 기울기 자르기 (v4 추가: 학습 안정화)
            opt.step()                           # 경사하강
            step += 1
    model.eval()                                 # 평가 모드
    correct = 0
    with torch.no_grad():
        for x, y in test:
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()  # 맞힌 개수
    params = sum(p.numel() for p in model.parameters())   # 파라미터 수 (픽셀 좌표는 buffer라 안 셈)
    return params, correct / len(test.dataset)   # (파라미터 수, 정확도)


def compare(name, make_model, train, test, seeds=(0, 1, 2)):
    # 같은 모델을 시드만 바꿔 여러 번 학습하고, 정확도 평균과 범위를 출력
    accs = []                                    # 시드별 정확도를 모을 목록
    for seed in seeds:
        torch.manual_seed(seed)                  # 무작위 출발점 고정
        params, acc = run(make_model(), train, test)
        accs.append(acc)
        print(f'  {name} seed={seed}: {acc:.4f}')
    mean = sum(accs) / len(accs)                 # 평균
    print(f'{name} | 파라미터 {params} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f}\n')


def save_fields(model, path='v4_fields.png', n=64):
    # 학습된 은닉 노드 n개가 이미지에서 무엇을 보는지 그림으로 저장
    # 밝은 곳 = + 연결(흥분), 어두운 곳 = - 연결(억제), 중간 회색 = 거의 0
    with torch.no_grad():
        w = model.l1.weight()[:, :n].t().cpu()   # (n x 784): 은닉 노드마다 픽셀 784개에 대한 연결 강도
        w = w / (w.abs().amax(dim=1, keepdim=True) + 1e-8)   # 노드마다 -1~1로 맞춤
        img = (w * 0.5 + 0.5).view(n, 1, 28, 28) # 0~1 범위의 28x28 그림으로 (0.5 = 연결 0)
        save_image(img, path, nrow=8, padding=2) # 8칸씩 줄 맞춰 한 장으로 저장
    print(f'은닉 노드 {n}개의 수용 영역 그림을 {path}에 저장했어요.')


# ============================================================
# 5. 실행 부분
# ============================================================
if __name__ == '__main__':
    tf = transforms.ToTensor()                   # 이미지를 숫자 텐서로
    train = torch.utils.data.DataLoader(datasets.FashionMNIST('data', True, tf, download=True), batch_size=128, shuffle=True)
    test  = torch.utils.data.DataLoader(datasets.FashionMNIST('data', False, tf, download=True), batch_size=1000)

    # 파라미터 수를 맞춘 쌍끼리 비교
    compare('MLP h=11    ', lambda: small_mlp(11),     train, test)   # 8,755개
    compare('Field v4 K=4', lambda: FieldModelV4(k=4), train, test)   # 8,970개
    compare('MLP h=19    ', lambda: small_mlp(19),     train, test)   # 15,115개
    compare('Field v4 K=8', lambda: FieldModelV4(k=8), train, test)   # 15,114개

    # 은닉 노드가 실제로 무엇을 배웠는지 그림으로 확인 (K=8 모델을 한 번 더 학습해서 저장)
    torch.manual_seed(0)
    model = FieldModelV4(k=8)
    run(model, train, test)
    save_fields(model, 'v4_fields_fashion.png')
