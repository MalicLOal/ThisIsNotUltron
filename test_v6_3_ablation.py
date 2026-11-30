# ============================================================
# v6.3 하나씩 빼 보기 테스트 (주석 버전)
#
# 목적: v6.3에서 함께 넣은 세 가지 중 어느 것이 효과였는지 가려내기
#   기준(전부 켬): 퍼짐 4번 + 구 전체에서 답 읽기 + 피곤하면 장 좁아짐 → 이미 돌림: 평균 0.9744
#
# 이번에 돌리는 모델 4개 (각각 시드 3개)
#   0. MLP h=61                     : 비교 기준 (48,505개)
#   1. "퍼짐 횟수" 뺌              : 퍼짐 8번 (v6.2와 같은 횟수) + 나머지 두 개는 켬
#   2. "구 전체에서 답 읽기" 뺌    : 겉면 256개에서만 답 읽음 + 나머지 두 개는 켬 (출력층이 작아져 38,410개)
#   3. "피곤하면 장 좁아짐" 뺌     : 넓은 장만 씀 + 나머지 두 개는 켬
#   → 뺐을 때 많이 떨어지는 것이 효과가 컸던 것
#   (INCLUDE_FULL = True로 바꾸면 기준 모델도 다시 돌려서 같은 조건에서 비교함)
#
# 바뀐 줄에는 "테스트" 표시가 있음. 모델 구조 자체는 v6.3과 같고, 켜고 끄는 스위치만 추가함.
#
# ---- 아래는 v6.3 설명 ----
# 장(Field) 연결 신경망 v6.3 - 세 가지 개선을 넣은 구형 모델
#
# v6.2 결과: 퍼짐 8번 96.25% > 퍼짐 1번 95.68% (구 안의 연결이 도움이 됨), 같은 크기 MLP 96.75%
#
# v6.3에서 바뀐 것 (v6.3 표시가 있는 줄)
#   1. 생각하는 시간 비교: 퍼짐 횟수를 4번, 8번, 12번으로 바꿔 가며 돌림
#   2. 답 읽는 곳: 겉면 256개만이 아니라 구 전체 1,280개 노드의 (걸음 평균) 상태에서 답을 읽음
#      → 핵심층이 계산한 것도 답에 직접 반영됨
#      → 대신 출력층이 256→10에서 1280→10으로 커져서 파라미터가 48,650개가 됨
#   3. 피로하면 장이 좁아짐:
#      노드마다 "넓은 장"(원래 크기)과 "좁은 장"(반경 절반)을 둘 다 계산해 두고,
#      피로도가 높을수록 좁은 장 쪽 비율을 높여서 신호를 보냄
#        섞는 비율 = 피로도 / (1 + 피로도)  → 안 피곤하면 0(넓은 장만), 많이 피곤하면 1에 가까움(좁은 장 위주)
#      → 피곤한 노드는 가까운 이웃에만 신호가 닿음. 추가 파라미터는 없음
#
# 비교: 파라미터를 맞춘 MLP h=61 (48,505개)  vs  구형 v6.3 (48,650개)
#
# ---- 아래는 v6.2 설명 ----
# 장(Field) 연결 신경망 v6.2 - 구 전체가 입력을 받는 구형 모델
#
# v6.1에서 바뀐 것: 입구 하나만 바꿈
#   v6.1 문제: 이미지가 구 앞쪽 겉면 노드 50개로만 들어가서, 784칸이 50칸으로 눌려 흐려짐
#   v6.2 해결: 구 안의 노드 1,280개 "전부"가 이미지를 직접 받음 (단어 조각 사전처럼 필요한 정보를 다 넣기)
#     - 노드마다 이미지 위에 "눈 덩어리" 1개를 가짐 (v4에서 잘 됐던 방식)
#         덩어리: 중심(x, y), 가로/세로 반경, 회전 각도, 세기(+/-) → 노드당 숫자 6개
#     - 덩어리의 시작 위치 = 그 노드를 구 앞에서 봤을 때의 위치
#         (구를 앞에서 비추면 노드가 이미지의 어디쯤에 겹쳐 보이는지 → 위치의 의미를 살림)
#     - 이미지 784칸 → 노드 1,280개 전부에 들어감 (겉면만이 아니라 중간, 핵심까지)
#   나머지(휴식기, 장 연결, 8걸음 퍼짐, 겉면 평균 읽기)는 v6.1과 같음
#
# 같이 하는 확인 실험: 구 안쪽이 실제로 도움이 되나?
#   A. 퍼짐 1번: 노드들이 이미지를 받기만 하고 서로 신호를 주고받지 않음
#   B. 퍼짐 8번: 이미지를 받은 뒤 장을 통해 서로 신호를 주고받음
#   → B가 A보다 높으면 "구 안의 연결이 일을 한다"는 증거
#
# 비교: 파라미터를 맞춘 MLP h=48 (38,170개)  vs  구형 v6.2 (38,410개)
# GPU에서 돌리면 금방 끝나서 시드 3개씩 돌림
#
# ---- 아래는 v6.1 설명 ----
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
SEEDS = [0, 1, 2]                    # 시드 목록 (GPU라 3개씩. 느리면 [0]으로)
STEPS = 8                            # 신호가 퍼지는 기본 횟수 (= 생각하는 시간)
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

    def __init__(self, n_classes=10, steps=8, read_all=True, narrow=True):   # 테스트: read_all = 구 전체에서 답 읽기 켬/끔, narrow = 피곤하면 장 좁아짐 켬/끔
        super().__init__()
        self.read_all, self.narrow = read_all, narrow       # 테스트: 스위치 저장
        self.steps = steps
        pos = build_nodes()                                 # 노드 위치 (고정)
        n = pos.shape[0]                                    # 전체 노드 수 (1,280개)
        self.register_buffer('pos', pos)                    # 학습 안 하는 값으로 저장
        self.n = n

        # --- v6.2 입력: 노드 1,280개 전부가 이미지 위에 눈 덩어리 1개씩 (노드당 숫자 6개) ---
        ys, xs = torch.meshgrid(torch.arange(28), torch.arange(28), indexing='ij')   # 28x28 격자
        pix = torch.stack([(xs.flatten().float() - 13.5) / 13.5,             # 픽셀 x 좌표 (-1~1)
                           (ys.flatten().float() - 13.5) / 13.5], dim=1)     # 픽셀 y 좌표 (-1~1)
        self.register_buffer('pix', pix)                    # (784 x 2), 고정
        start = (pos[:, :2] / 0.95).clamp(-0.9, 0.9)        # 노드를 구 앞에서 봤을 때 이미지 위 위치 (x, y만 사용)
        self.eye_c   = nn.Parameter(start + 0.05 * torch.randn(n, 2))        # 눈 덩어리 중심 (그 위치에서 시작)
        self.eye_r   = nn.Parameter(math.log(0.15) + 0.2 * torch.randn(n, 2))   # 가로/세로 반경(log). 0.15 ≈ 픽셀 2칸
        self.eye_ang = nn.Parameter(torch.rand(n) * math.pi)                 # 회전 각도
        self.eye_amp = nn.Parameter(torch.randn(n) * 0.5)                    # 세기 (+면 밝을 때 켜짐, -면 어두울 때 켜짐)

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
        self.readout = nn.Linear(n if self.read_all else N_SURF, n_classes)   # 테스트: 켜면 1,280개 → 10, 끄면 겉면 256개 → 10

        self.register_buffer('no_self', 1 - torch.eye(n))   # 자기 자신과의 연결은 없앰

    def field(self, center, log_r, rot, shrink=1.0):        # v6.3: shrink = 반경 배율 (0.5면 반경이 절반인 좁은 장)
        # 모든 (보내는 노드 i, 받는 노드 j)에 대해: j의 위치가 i의 장 안에 얼마나 들어가 있나 (0~1)
        diff = self.pos[None, :, :] - center[:, None, :]    # 받는 노드 위치 - 장 중심: (n x n x 3)
        local = torch.einsum('ikl,ijk->ijl', rot, diff)     # 장의 회전 방향 기준 좌표로 바꿈
        r = torch.exp(log_r.clamp(math.log(0.03), math.log(1.5))) * shrink   # 축별 반경 (범위 제한) x 배율
        return torch.exp(-0.5 * (local / r[:, None, :]).pow(2).sum(-1))   # 타원체 가우시안 (n x n)

    def eye_weight(self):
        # v6.2: 픽셀 784개 → 노드 1,280개 입력 연결 강도 표 (784 x 1280), v4의 눈 덩어리와 같은 계산
        r2 = torch.exp(2 * self.eye_r.clamp(math.log(0.03), math.log(1.0)))  # 반경 제곱 (범위 제한)
        dx = self.pix[:, 0, None] - self.eye_c[None, :, 0]  # 픽셀과 덩어리 중심의 x 차이 (784 x 1280)
        dy = self.pix[:, 1, None] - self.eye_c[None, :, 1]  # y 차이
        cos, sin = torch.cos(self.eye_ang), torch.sin(self.eye_ang)   # 회전 각도
        u =  cos * dx + sin * dy                            # 타원 긴 축 방향 거리
        v = -sin * dx + cos * dy                            # 타원 짧은 축 방향 거리
        g = torch.exp(-(u.pow(2) / (2 * r2[:, 0]) + v.pow(2) / (2 * r2[:, 1])))   # 회전 타원 가우시안
        return g * self.eye_amp                             # 세기 곱하기 → (784 x 1280)

    def weight(self, shrink=1.0):
        # 노드 i → 노드 j 연결 강도 표 (n x n) = 흥분 장 - 억제 장
        rot = quat_to_matrix(self.quat)                     # 노드마다 회전 행렬
        w = torch.exp(self.a_exc)[:, None] * self.field(self.c_exc, self.r_exc, rot, shrink) \
          - torch.exp(self.a_inh)[:, None] * self.field(self.c_inh, self.r_inh, rot, shrink)
        return w * self.no_self                             # 자기 연결 제거

    def forward(self, x, record=False):
        b = x.shape[0]                                      # 이미지 수
        x = x.flatten(1)                                    # (b x 784)
        w_wide   = self.weight(1.0)                         # v6.3: 넓은 장 (원래 크기)
        w_narrow = self.weight(0.5) if self.narrow else None   # 테스트: 장 좁아짐을 끄면 좁은 장은 계산하지 않음
        gain = 2 * torch.sigmoid(self.gain_raw)             # 노드별 증폭률 (0~2)

        drive = x @ self.eye_weight()                       # v6.2: 노드 1,280개 전부가 자기 눈 덩어리로 이미지를 받음 (b x 1280)

        brake = torch.exp(self.brake_raw)                   # v6.1: 노드별 브레이크 세기 (양수)
        keep  = torch.sigmoid(self.recover_raw)             # v6.1: 피로도가 다음 걸음에 남는 비율 (0~1, 작을수록 빨리 회복)

        s = torch.zeros(b, self.n, device=x.device)         # 노드 상태 (처음엔 전부 0 = 꺼짐)
        tired = torch.zeros(b, self.n, device=x.device)     # v6.1: 노드별 피로도 (처음엔 0)
        all_sum = torch.zeros(b, self.n, device=x.device)   # v6.3: 구 전체 노드 상태를 걸음마다 모아 둘 곳
        history = []                                        # 영역별 활동 기록 (진단용)
        for t in range(self.steps):                         # 신호가 물결처럼 퍼지는 반복 (v6.2: 횟수를 모델마다 정함)
            if self.narrow:                                 # 테스트: 장 좁아짐 켰을 때 (v6.3과 같음)
                mix = tired / (1 + tired)                   # 피로할수록 1에 가까워지는 섞는 비율
                spread = (s * (1 - mix)) @ w_wide + (s * mix) @ w_narrow   # 쌩쌩하면 넓은 장, 피곤하면 좁은 장
            else:                                           # 테스트: 장 좁아짐 껐을 때 (v6.2와 같음)
                spread = s @ w_wide                         # 언제나 넓은 장만 씀
            u = gain * spread + drive + self.bias           # 이웃 장에서 받은 신호 x 증폭률 + 입력 + 기본값
            u = u - brake * tired                           # v6.1: 피로한 노드는 그만큼 덜 켜짐 (휴식기)
            s = torch.tanh(F.relu(u))                       # 부드러운 문턱(ReLU) + 0~1로 묶기(tanh) → 폭발 방지
            tired = keep * tired + s                        # v6.1: 피로도 = 회복하고 남은 피로 + 이번에 켜진 만큼 새로 쌓임
            all_sum = all_sum + s                           # v6.3: 구 전체 상태를 걸음마다 더해 둠
            if record:
                history.append(s.detach())
        # v6.1: 휴식기 때문에 겉면 노드가 켜졌다 쉬었다 하므로, 마지막 순간만 읽으면 겉면이 쉬는 중일 수 있음
        #       → 8걸음 동안 겉면 상태의 평균을 읽어서 답 (겉면에 '돌아온 신호'를 전부 모아 보는 셈)
        avg = all_sum / self.steps                          # 걸음 평균 상태
        out = self.readout(avg if self.read_all else avg[:, :N_SURF])   # 테스트: 켜면 구 전체, 끄면 겉면 256개만 읽음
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
def pad(text, width):
    # 한글은 화면에서 영어 글자 두 칸을 차지해서, 칸 수를 직접 세어 오른쪽을 공백으로 채움 (표 줄 맞추기용)
    import unicodedata                                      # 글자가 넓은 글자(한글 등)인지 알려 주는 도구
    used = sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in text)   # 화면에서 차지하는 칸 수
    return text + ' ' * max(0, width - used)                # 모자란 만큼 공백 붙이기


def print_summary(results, title, save_as):
    # v6.3+: 이번에 돌린 모델들의 결과를 마지막에 표 하나로 모아서 보여 주고, 글자 파일로도 저장
    base = results[0]                                       # 맨 처음 모델(MLP)을 비교 기준으로 씀
    lines = []                                              # 화면에 찍을 줄들을 모아 둘 목록
    bar = '=' * 100                                         # 구분선
    lines += [bar, ' ' + title, bar]                        # 제목
    lines.append(' ' + pad('모델', 30) + '| ' + pad('파라미터', 9) + '| ' + pad('평균', 7) + '| '
                 + pad('범위', 14) + '| ' + pad('MLP와 차이', 11) + '| ' + pad('시드별', 22) + '| 판정')   # 표 머리줄
    lines.append('-' * 100)
    for r in results:                                       # 모델 하나씩
        diff = r['mean'] - base['mean']                     # 기준(MLP) 평균과의 차이
        if r is base:                                       # 기준 모델 자신이면
            verdict = '기준'
        elif r['min'] > base['max']:                        # 내 최저점이 기준 최고점보다 높으면 → 범위가 안 겹치게 이김
            verdict = '이김 (범위 안 겹침)'
        elif r['max'] < base['min']:                        # 내 최고점이 기준 최저점보다 낮으면 → 확실히 짐
            verdict = '짐 (범위 안 겹침)'
        else:                                               # 범위가 겹치면 → 우연일 수도 있어서 비김으로 봄
            verdict = '비김 (범위 겹침)'
        lines.append(' ' + pad(r['name'].strip(), 30)       # 모델 이름
                     + '| ' + pad(f'{r["params"]:,}', 9)    # 파라미터 수 (세 자리마다 쉼표)
                     + '| ' + pad(f'{r["mean"]:.4f}', 7)    # 평균 정확도
                     + '| ' + pad(f'{r["min"]:.4f}~{r["max"]:.4f}', 14)   # 범위
                     + '| ' + pad(f'{diff:+.4f}', 11)       # 기준과 차이 (+면 더 좋음)
                     + '| ' + pad(' '.join(f'{a:.4f}' for a in r['accs']), 22)   # 시드별 정확도
                     + '| ' + verdict)                      # 판정
    lines.append('-' * 100)
    lines.append(' 판정: 시드별 최저~최고 범위가 맨 위 기준과 안 겹쳐야 "확실히" 이기거나 진 것')   # 판정 기준 설명
    lines.append(bar)
    text = '\n'.join(lines)                                 # 줄들을 하나의 글로 합침
    print('\n' + text)                                      # 화면에 출력
    with open(save_as, 'w', encoding='utf-8') as f:         # 같은 내용을 파일로 저장 (발표 자료나 GitHub에 붙이기 쉽게)
        f.write(text + '\n')
    print(f' → 이 표를 {save_as} 파일에도 저장했어요.')


if __name__ == '__main__':
    tf = transforms.ToTensor()
    dataset = getattr(datasets, DATASET)
    train = torch.utils.data.DataLoader(dataset('data', True, tf, download=True), batch_size=128, shuffle=True)
    test  = torch.utils.data.DataLoader(dataset('data', False, tf, download=True), batch_size=1000)

    results = []                                            # v6.3+: 이번 실험 결과를 모아 두는 목록 (마지막 정리 표에 씀)

    def compare(name, make_model, show_activity=False):
        # 같은 모델을 시드만 바꿔 여러 번 학습하고, 평균과 범위를 출력
        accs = []
        for seed in SEEDS:
            torch.manual_seed(seed)                         # 무작위 출발점 고정
            model = make_model()
            p, acc = run(model, train, test)
            accs.append(acc)
            print(f'  {name} seed={seed}: {acc:.4f}')
        print(f'{name} | 파라미터 {p} | 평균 {sum(accs) / len(accs):.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f}')
        results.append({'name': name, 'params': p, 'accs': accs,           # v6.3+: 정리 표에 쓰려고 결과 저장
                        'mean': sum(accs) / len(accs), 'min': min(accs), 'max': max(accs)})
        if show_activity:
            report_activity(model, test)                    # 마지막 시드 모델의 활동 표
        print()

    INCLUDE_FULL = False                                    # 테스트: True로 바꾸면 기준(전부 켬) 모델도 다시 돌림

    compare('0. MLP h=61                 ', lambda: small_mlp(61))
    if INCLUDE_FULL:
        compare('기준: 전부 켬 (퍼짐 4번)    ', lambda: SphereFieldNet(steps=4))
    compare('1. 퍼짐 횟수 뺌 (8번)       ', lambda: SphereFieldNet(steps=8))
    compare('2. 구 전체 읽기 뺌 (겉면만) ', lambda: SphereFieldNet(steps=4, read_all=False))
    compare('3. 장 좁아짐 뺌 (넓은 장만) ', lambda: SphereFieldNet(steps=4, narrow=False))

    print('참고 (이미 돌린 결과)')
    print('  기준: 전부 켬 (퍼짐 4번, 48,650개) | 평균 0.9744 (범위 0.9722 ~ 0.9756)')
    print('  MLP h=61 (지난번)                  | 평균 0.9683')
    print('  구형 v6   (겉면 50개 입구)          | 정확도 0.9042')
    print('  구형 v6.1 (겉면 50개 입구 + 휴식기) | 정확도 0.9108')
    print('  v4 K=4    (8,970개)                 | 정확도 0.9676 (시드 3개 평균)')
    print('  구형 v6.2 퍼짐 8번 (38,410개)       | 정확도 0.9625 (시드 3개 평균), 같은 크기 MLP h=48 0.9675')

    print_summary(results, '빼기 실험 결과 정리 (이번 실행)', 'result_ablation_v6_3.txt')   # v6.3+: 이번에 돌린 결과를 맨 마지막에 표로 정리
