# ============================================================
# 장(Field) 연결 신경망 v6 - 구형 모델 (주석 버전)
#
# 처음 그린 그림을 그대로 옮긴 첫 버전:
#   - 3차원 구 안을 노드로 채운다 (층 없음, 영역은 밀도만 다름)
#       겉면 256개 (반지름 0.95, 고르게)
#       중간 512개 (반지름 0.5 ~ 0.9)
#       핵심 512개 (반지름 0 ~ 0.5) → 좁은 공간에 같은 수라 가장 빽빽함
#   - 모든 노드가 자기 장을 가진다 (흥분 장 + 억제 장)
#       장은 회전된 타원체 → 공, 타원, 송곳 모양이 다 가능
#       장의 중심은 노드 위치와 따로 학습 → 한쪽으로만 뻗는 손전등 모양 가능 (비대칭)
#   - 영역 구분 없이, 노드 B가 노드 A의 장 안에 있으면 A → B로 신호가 간다
#   - 입력은 겉면으로: 이미지를 구 앞쪽 겉면에 망막처럼 비춤 (파라미터 0개)
#   - 신호가 물결처럼 8번 퍼진 뒤, 겉면 노드들의 상태를 읽어서 답을 냄
#   - 생명주기: 노드마다 "신호를 얼마나 줄여서/키워서 넘길지" 증폭률을 학습
#       1보다 작으면 신호가 줄어듦 (TTL처럼), 1보다 크면 증폭 (중계소)
#   - 폭발 방지: 노드 상태를 0~1 사이로 부드럽게 묶음 + 억제 장 + 기울기 자르기
#
# 아직 안 넣은 것 (다음 버전 후보):
#   - 신호 세기에 따라 장 넓이가 바뀌는 것 (이번엔 장 모양이 입력과 상관없이 고정)
#   - 켜진 노드만 계산하는 진짜 희소 계산 (이번엔 전부 계산하되, 몇 %가 켜졌는지만 측정)
#   - 비상구 경로, 거미줄 뼈대, 언어 입력
#
# 왜 MNIST부터?: 구 구조가 "학습이 되기는 하는지"를 비교 기준이 있는 문제로 먼저 확인하려고.
#               입구만 바꾸면 되는 구조라, 확인되면 글자 입력(언어)으로 넘어감.
#
# 비교: 파라미터 수를 맞춘 작은 MLP (h=36, 28,630개)  vs  구형 모델 (약 28,400개)
# 실행 시간: CPU 기준 모델 하나에 10~20분 정도 예상 (노드끼리 전부 장을 계산하느라)
# ============================================================

import math                          # 원주율, 로그 같은 수학 함수
import torch                         # PyTorch 본체
import torch.nn as nn                # 신경망 부품
import torch.nn.functional as F      # 손실 함수 등
from torchvision import datasets, transforms   # 데이터셋, 이미지 변환

# --- 실험 설정 ---
SEEDS = [0]                          # 시드 목록 (오래 걸려서 일단 1개. 결과 보고 늘리면 됨)
STEPS = 8                            # 신호가 퍼지는 횟수 (= 생각하는 시간)
DATASET = 'MNIST'                    # 'MNIST' 또는 'FashionMNIST'
N_SURF, N_MID, N_CORE = 256, 512, 512   # 영역별 노드 수


# ============================================================
# 1. 구 안에 노드 배치하기 (위치는 고정, 학습 안 함)
# ============================================================
def fibonacci_sphere(n, radius):
    # 구 겉면에 점 n개를 고르게 뿌리는 방법 (해바라기 씨 배열과 같은 원리)
    i = torch.arange(n).float() + 0.5                       # 0.5, 1.5, 2.5, ...
    phi = torch.acos(1 - 2 * i / n)                         # 위아래 각도
    theta = math.pi * (1 + 5 ** 0.5) * i                    # 둘레 각도 (황금비로 돌려서 고르게)
    xyz = torch.stack([torch.cos(theta) * torch.sin(phi),   # x
                       torch.sin(theta) * torch.sin(phi),   # y
                       torch.cos(phi)], dim=1)              # z
    return xyz * radius                                     # (n x 3)

def random_shell(n, r_in, r_out, gen):
    # 반지름 r_in ~ r_out 사이 껍질 안에 점 n개를 부피 기준으로 고르게 뿌림
    v = torch.randn(n, 3, generator=gen)                    # 무작위 방향
    v = v / v.norm(dim=1, keepdim=True)                     # 길이 1로 맞춤
    u = torch.rand(n, generator=gen)                        # 0~1 무작위 수
    r = (r_in ** 3 + (r_out ** 3 - r_in ** 3) * u) ** (1 / 3)   # 부피가 고르게 되는 반지름
    return v * r[:, None]                                   # (n x 3)

def build_nodes():
    gen = torch.Generator().manual_seed(1234)               # 배치는 시드와 상관없이 항상 같게
    surf = fibonacci_sphere(N_SURF, 0.95)                   # 겉면
    mid  = random_shell(N_MID, 0.5, 0.9, gen)               # 중간
    core = random_shell(N_CORE, 0.0, 0.5, gen)              # 핵심
    return torch.cat([surf, mid, core], dim=0)              # (전체 노드 x 3), 앞에서부터 겉면 → 중간 → 핵심


def pixel_on_sphere():
    # 28x28 이미지를 구 앞쪽(z < 0) 겉면에 망막처럼 비춘 위치
    ys, xs = torch.meshgrid(torch.arange(28), torch.arange(28), indexing='ij')
    x = (xs.flatten().float() - 13.5) / 13.5 * 0.8          # -0.8 ~ 0.8
    y = (ys.flatten().float() - 13.5) / 13.5 * 0.8
    d = torch.stack([x, y, -torch.ones(784)], dim=1)        # 앞쪽을 향하는 방향
    return d / d.norm(dim=1, keepdim=True) * 0.95           # 겉면 위의 점 (784 x 3)


def quat_to_matrix(q):
    # 쿼터니언(회전을 숫자 4개로 나타내는 방법) → 3x3 회전 행렬
    q = q / q.norm(dim=1, keepdim=True)                     # 길이 1로 맞춤
    w, x, y, z = q.unbind(1)
    return torch.stack([
        torch.stack([1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)], 1),
        torch.stack([2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)], 1),
        torch.stack([2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)], 1)], 1)   # (노드 x 3 x 3)


# ============================================================
# 2. 구형 장 네트워크
# ============================================================
class SphereFieldNet(nn.Module):

    def __init__(self, n_classes=10):
        super().__init__()
        pos = build_nodes()                                 # 노드 위치 (고정)
        n = pos.shape[0]                                    # 전체 노드 수 (1,280개)
        self.register_buffer('pos', pos)                    # 학습 안 하는 값으로 저장
        self.n = n

        # --- 입력: 이미지를 겉면에 비추는 고정 연결 (파라미터 0개) ---
        pix = pixel_on_sphere()                             # 픽셀의 구 위 위치 (784 x 3)
        d2 = torch.cdist(pix, pos[:N_SURF]).pow(2)          # 픽셀과 겉면 노드 사이 거리 제곱 (784 x 256)
        k = torch.exp(-d2 / (2 * 0.08 ** 2))                # 가까운 픽셀만 받음 (망막의 수용 영역)
        k = k / (k.sum(0, keepdim=True) + 1e-8)             # 겉면 노드마다 받은 값이 평균이 되게
        self.register_buffer('retina', k)                   # (784 x 256)
        self.in_gain = nn.Parameter(torch.full((N_SURF,), 2.0))   # 겉면 노드마다 입력 증폭 (학습)

        # --- 장의 시작 위치: 겉면 노드는 안쪽을 비추는 손전등, 안쪽 노드는 자기 주변 ---
        base = pos.clone()
        base[:N_SURF] = pos[:N_SURF] * 0.85                 # 겉면 노드의 장 중심을 구 안쪽으로 살짝 밀어 둠

        # --- 노드마다 갖는 장 (모두 학습됨) ---
        self.c_exc = nn.Parameter(base + 0.1 * torch.randn(n, 3))   # 흥분 장 중심 (노드 위치와 따로 → 비대칭 가능)
        self.c_inh = nn.Parameter(base + 0.1 * torch.randn(n, 3))   # 억제 장 중심
        self.r_exc = nn.Parameter(torch.full((n, 3), math.log(0.25)))        # 흥분 장 축별 반경(log) → 타원체/송곳
        self.r_inh = nn.Parameter(torch.full((n, 3), math.log(0.25 * 1.6)))  # 억제 장은 1.6배 넓게 시작
        self.quat  = nn.Parameter(torch.tensor([1.0, 0, 0, 0]).repeat(n, 1) + 0.1 * torch.randn(n, 4))  # 장의 회전 방향
        self.a_exc = nn.Parameter(torch.full((n,), math.log(0.15)))  # 흥분 세기(log → 항상 양수)
        self.a_inh = nn.Parameter(torch.full((n,), math.log(0.04)))  # 억제 세기(log)

        # --- 생명주기 / 중계소: 노드마다 신호를 줄일지 키울지 ---
        g0 = torch.full((n,), 0.9)                          # 겉면, 중간: 0.9배 (조금씩 줄어듦)
        g0[N_SURF + N_MID:] = 1.0                           # 핵심: 1.0배 (줄이지 않음, 학습하며 중계소가 될 수 있음)
        self.gain_raw = nn.Parameter(torch.log(g0 / (2 - g0)))   # 증폭률 = 2 x 시그모이드(이 값) → 0~2 사이
        self.bias = nn.Parameter(torch.zeros(n))            # 노드마다 기본값

        # --- 출력: 겉면 노드 상태를 읽어서 답 ---
        self.readout = nn.Linear(N_SURF, n_classes)         # 256 → 10

        self.register_buffer('no_self', 1 - torch.eye(n))   # 자기 자신과의 연결은 없앰

    def field(self, center, log_r, rot):
        # 모든 (보내는 노드 i, 받는 노드 j)에 대해: j의 위치가 i의 장 안에 얼마나 들어가 있나 (0~1)
        diff = self.pos[None, :, :] - center[:, None, :]    # 받는 노드 위치 - 장 중심: (n x n x 3)
        local = torch.einsum('ikl,ijk->ijl', rot, diff)     # 장의 회전 방향 기준 좌표로 바꿈
        r = torch.exp(log_r.clamp(math.log(0.03), math.log(1.5)))   # 축별 반경 (범위 제한으로 안정화)
        return torch.exp(-0.5 * (local / r[:, None, :]).pow(2).sum(-1))   # 타원체 가우시안 (n x n)

    def weight(self):
        # 노드 i → 노드 j 연결 강도 표 (n x n) = 흥분 장 - 억제 장
        rot = quat_to_matrix(self.quat)                     # 노드마다 회전 행렬
        w = torch.exp(self.a_exc)[:, None] * self.field(self.c_exc, self.r_exc, rot) \
          - torch.exp(self.a_inh)[:, None] * self.field(self.c_inh, self.r_inh, rot)
        return w * self.no_self                             # 자기 연결 제거

    def forward(self, x, record=False):
        b = x.shape[0]                                      # 이미지 수
        x = x.flatten(1)                                    # (b x 784)
        w = self.weight()                                   # 연결 강도 표 (이번 걸음에 한 번만 계산)
        gain = 2 * torch.sigmoid(self.gain_raw)             # 노드별 증폭률 (0~2)

        drive = torch.zeros(b, self.n, device=x.device)     # 노드별 외부 입력
        drive[:, :N_SURF] = (x @ self.retina) * self.in_gain   # 겉면 노드에만 이미지가 들어옴

        s = torch.zeros(b, self.n, device=x.device)         # 노드 상태 (처음엔 전부 0 = 꺼짐)
        history = []                                        # 영역별 활동 기록 (진단용)
        for t in range(STEPS):                              # 신호가 물결처럼 퍼지는 반복
            u = gain * (s @ w) + drive + self.bias          # 이웃 장에서 받은 신호 x 증폭률 + 입력 + 기본값
            s = torch.tanh(F.relu(u))                       # 부드러운 문턱(ReLU) + 0~1로 묶기(tanh) → 폭발 방지
            if record:
                history.append(s.detach())
        out = self.readout(s[:, :N_SURF])                   # 마지막 상태에서 겉면 노드를 읽어 답
        return (out, history) if record else out


def small_mlp(h):                                           # 비교용 작은 MLP
    return nn.Sequential(nn.Flatten(), nn.Linear(784, h), nn.ReLU(), nn.Linear(h, 10))


# ============================================================
# 3. 학습과 평가
# ============================================================
def run(model, train, test, epochs=5, lr=3e-3):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'   # GPU 있으면 GPU
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        model.train()
        for i, (x, y) in enumerate(train):
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x), y)             # 순전파 + 오차
            opt.zero_grad()
            loss.backward()                                 # 역전파 (8번 퍼진 과정 전체를 거꾸로)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 기울기 자르기
            opt.step()
            if i % 100 == 0:                                # 오래 걸리니까 중간 상황 출력
                print(f'    epoch {ep + 1} batch {i}/{len(train)} loss {loss.item():.3f}')
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in test:
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
    params = sum(p.numel() for p in model.parameters())
    return params, correct / len(test.dataset)


def report_activity(model, test):
    # 신호가 구 안에서 어떻게 퍼졌는지: 걸음마다 영역별로 켜진 노드 비율
    dev = next(model.parameters()).device
    x, _ = next(iter(test))                                 # 시험 이미지 1,000장
    with torch.no_grad():
        _, hist = model(x.to(dev), record=True)
    a, b = N_SURF, N_SURF + N_MID
    print('  걸음 | 겉면  중간  핵심  (켜진 노드 비율, 0.05 이상)')
    for t, s in enumerate(hist):
        on = (s > 0.05).float()
        print(f'  {t + 1:>4} | {on[:, :a].mean():.2f}  {on[:, a:b].mean():.2f}  {on[:, b:].mean():.2f}')
    gain = (2 * torch.sigmoid(model.gain_raw)).cpu()
    print(f'  증폭률 평균  겉면 {gain[:a].mean():.2f} | 중간 {gain[a:b].mean():.2f} | 핵심 {gain[b:].mean():.2f}'
          f'  (1보다 크면 중계소처럼 신호를 키움)')


# ============================================================
# 4. 실행
# ============================================================
if __name__ == '__main__':
    tf = transforms.ToTensor()
    dataset = getattr(datasets, DATASET)
    train = torch.utils.data.DataLoader(dataset('data', True, tf, download=True), batch_size=128, shuffle=True)
    test  = torch.utils.data.DataLoader(dataset('data', False, tf, download=True), batch_size=1000)

    for seed in SEEDS:
        torch.manual_seed(seed)
        print(f'MLP h=36 학습 중 (seed={seed})...')
        p, acc = run(small_mlp(36), train, test)
        print(f'MLP h=36       | 파라미터 {p} | 정확도 {acc:.4f}\n')

        torch.manual_seed(seed)
        print(f'구형 모델 학습 중 (seed={seed}, 노드 {N_SURF + N_MID + N_CORE}개, 퍼짐 {STEPS}번)...')
        model = SphereFieldNet()
        p, acc = run(model, train, test)
        print(f'구형 모델 v6   | 파라미터 {p} | 정확도 {acc:.4f}')
        report_activity(model, test)
        print()
