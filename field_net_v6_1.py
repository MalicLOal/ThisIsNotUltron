# ============================================================
# 장(Field) 연결 신경망 v6.1 - 구형 모델 + 휴식기 (주석 버전)
#
# v6에서 바뀐 것: "휴식기" 하나만 추가 (다른 건 v6와 똑같이 둬서, 휴식기 효과만 보이게)
#   v6 문제: A가 B를 켜고 B가 다시 A를 켜는 메아리 때문에, 켜진 노드가 계속 늘기만 함
#            (핵심층이 1% → 66%까지 차오름)
#   v6.1 해결: 노드마다 "피로도"를 둔다
#     - 노드가 켜지면 피로도가 쌓임
#     - 피로도가 높은 동안은 신호를 받아도 잘 안 켜짐 (= 휴식기)
#     - 피로도는 걸음마다 조금씩 회복됨
#     - 피로도가 얼마나 세게 막을지(브레이크 세기), 얼마나 빨리 회복할지(회복 속도)는 노드마다 학습
#     - 겉면 노드도 켜졌다 쉬었다 하므로, 출력은 8걸음 동안의 겉면 상태 평균에서 읽음
#   → 켜졌던 노드가 잠깐 쉬니까 신호가 되돌아오지 못하고 앞으로 나아감 (물결처럼)
#
# v6 설명 (그대로):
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
# 비교: v6 결과(이미 돌림, 90.42%)와 나란히 출력. MLP는 다시 안 돌림 (h=36: 96.37%)
#       파라미터는 노드마다 2개(브레이크 세기, 회복 속도)가 늘어 30,986개
# 실행 시간: CPU 기준 15~25분 정도 예상 (구형 모델 하나만 돌림)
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

        # --- v6.1 추가: 휴식기 (피로도) ---
        self.brake_raw   = nn.Parameter(torch.full((n,), math.log(4.0)))   # 브레이크 세기(log → 항상 양수). 4에서 시작 (numpy 모의실험으로 정함)
        self.recover_raw = nn.Parameter(torch.zeros(n))     # 회복 속도: 시그모이드(이 값) = 피로도가 다음 걸음에 남는 비율. 0 → 0.5 (절반씩 회복)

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

        brake = torch.exp(self.brake_raw)                   # v6.1: 노드별 브레이크 세기 (양수)
        keep  = torch.sigmoid(self.recover_raw)             # v6.1: 피로도가 다음 걸음에 남는 비율 (0~1, 작을수록 빨리 회복)

        s = torch.zeros(b, self.n, device=x.device)         # 노드 상태 (처음엔 전부 0 = 꺼짐)
        tired = torch.zeros(b, self.n, device=x.device)     # v6.1: 노드별 피로도 (처음엔 0)
        surf_sum = torch.zeros(b, N_SURF, device=x.device)   # v6.1: 겉면 노드 상태를 걸음마다 모아 둘 곳
        history = []                                        # 영역별 활동 기록 (진단용)
        for t in range(STEPS):                              # 신호가 물결처럼 퍼지는 반복
            u = gain * (s @ w) + drive + self.bias          # 이웃 장에서 받은 신호 x 증폭률 + 입력 + 기본값
            u = u - brake * tired                           # v6.1: 피로한 노드는 그만큼 덜 켜짐 (휴식기)
            s = torch.tanh(F.relu(u))                       # 부드러운 문턱(ReLU) + 0~1로 묶기(tanh) → 폭발 방지
            tired = keep * tired + s                        # v6.1: 피로도 = 회복하고 남은 피로 + 이번에 켜진 만큼 새로 쌓임
            surf_sum = surf_sum + s[:, :N_SURF]             # v6.1: 겉면 상태를 걸음마다 더해 둠
            if record:
                history.append(s.detach())
        # v6.1: 휴식기 때문에 겉면 노드가 켜졌다 쉬었다 하므로, 마지막 순간만 읽으면 겉면이 쉬는 중일 수 있음
        #       → 8걸음 동안 겉면 상태의 평균을 읽어서 답 (겉면에 '돌아온 신호'를 전부 모아 보는 셈)
        out = self.readout(surf_sum / STEPS)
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
    print('  걸음 | 겉면  중간  핵심 | 연속  (켜진 노드 비율, 0.05 이상)')
    prev = None                                             # 바로 전 걸음에 켜져 있던 노드
    for t, s in enumerate(hist):
        on = (s > 0.05).float()
        # v6.1 추가: "연속" = 이번에 켜진 노드 중 바로 전 걸음에도 켜져 있던 비율
        #   1에 가까우면 계속 켜진 채로 차오르는 중, 낮으면 켜졌다 쉬었다 하며 물결처럼 움직이는 중
        if prev is None:
            cont = '  -  '
        else:
            cont = f'{((on * prev).sum() / (on.sum() + 1e-8)).item():.2f}'
        print(f'  {t + 1:>4} | {on[:, :a].mean():.2f}  {on[:, a:b].mean():.2f}  {on[:, b:].mean():.2f} | {cont}')
        prev = on
    gain = (2 * torch.sigmoid(model.gain_raw)).cpu()
    print(f'  증폭률 평균  겉면 {gain[:a].mean():.2f} | 중간 {gain[a:b].mean():.2f} | 핵심 {gain[b:].mean():.2f}'
          f'  (1보다 크면 중계소처럼 신호를 키움)')
    brake = torch.exp(model.brake_raw).cpu()                # v6.1: 학습된 브레이크 세기
    keep = torch.sigmoid(model.recover_raw).cpu()           # v6.1: 학습된 피로 유지 비율
    print(f'  브레이크 세기 평균  겉면 {brake[:a].mean():.2f} | 중간 {brake[a:b].mean():.2f} | 핵심 {brake[b:].mean():.2f}'
          f'  (시작값 4.00, 커질수록 휴식기가 강함)')
    print(f'  피로 유지 비율 평균  겉면 {keep[:a].mean():.2f} | 중간 {keep[a:b].mean():.2f} | 핵심 {keep[b:].mean():.2f}'
          f'  (시작값 0.50, 클수록 오래 쉼)')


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
        print(f'구형 모델 + 휴식기 학습 중 (seed={seed}, 노드 {N_SURF + N_MID + N_CORE}개, 퍼짐 {STEPS}번)...')
        model = SphereFieldNet()
        p, acc = run(model, train, test)
        print(f'구형 모델 v6.1 | 파라미터 {p} | 정확도 {acc:.4f}')
        report_activity(model, test)
        print()

    # 비교용: 이미 돌린 결과
    print('참고 (seed=0, 이미 돌린 결과)')
    print('  MLP h=36      | 파라미터 28630 | 정확도 0.9637')
    print('  구형 모델 v6  | 파라미터 28426 | 정확도 0.9042')
    print('  v6 활동 표:  걸음 1 | 0.16 0.03 0.01  →  걸음 4 | 0.33 0.31 0.09  →  걸음 8 | 0.54 0.58 0.66  (계속 차오름)')
