# ============================================================
# 차원 바꾸기 실험: 구를 4 / 8 / 16차원 공간에 만들면 어떻게 될까? (DIMS로 바꿀 수 있음)
#
# 질문: "가까운 것끼리 매끄럽게" 가정이 3차원에서는 너무 강해서 Fashion-MNIST에서 졌던 걸까?
#       차원을 올리면 "가깝다"의 뜻이 유연해지는데(어떤 축에선 가깝고 어떤 축에선 멂), 그러면 나아질까?
#
# 바꾸는 것: 노드 위치와 장(흥분/억제)이 놓이는 공간의 차원 수만 바꿈
# 그대로인 것: 노드 1,280개, 영역 비율(겉면 20% / 중간 40% / 핵심 40%), 눈 덩어리 입력,
#             휴식기, 피로하면 장이 좁아짐, 구 전체 읽기, 퍼짐 4번, 학습 방법 → 모두 v6.3과 같음
#
# 고차원에서 바꿔 준 것 두 가지
#   1. 장 회전: 3차원은 쿼터니언으로 돌릴 수 있지만, 차원이 높으면 회전값이 너무 많아져서(8차원 28개)
#      3차원이 아닐 때는 회전을 빼고 축마다 반경만 다르게 함
#      → 공정하게 보려고 "3차원인데 회전 없는 모델"도 같이 돌림
#   2. 장 반경: 차원이 높으면 노드끼리 더 멀어져서, 같은 반경이면 장이 아무에게도 안 닿음
#      → 시작 반경을 0.25 x √(차원/3)으로 키움 (3차원이면 원래대로 0.25)
#   3. 장 세기: 그래도 차원마다 장이 겹치는 정도가 조금씩 달라서(8차원은 3차원의 약 1.5배),
#      처음 받는 신호 크기가 3차원과 같아지도록 시작 세기를 맞춤 (실험 B에서 세기 조절이 효과 있었음)
#
# 비교하는 모델 (MNIST와 Fashion-MNIST 각각)
#   MLP h=61 (기준) / 4차원 / 8차원 / 16차원 / 가장 높은 차원(16차원)과 파라미터를 맞춘 MLP
#   * DIMS에 3을 넣으면 3차원 회전 없음/있음(= 원래 v6.3)도 같이 돌아감 (회전 있음은 원래 v6.3과 똑같이 만들어짐)
#
# 실행: field_net_v6_3.py, test_v6_3_nodes.py, test_v6_3_efficiency.py와 같은 폴더에서
#       python test_v6_3_dims.py
# 모든 실험이 끝나면 맨 마지막에 MNIST 표, Fashion 표가 나오고 result_dims_v6_3.txt에도 저장됨
# ============================================================

import math                          # 원주율, 로그, 제곱근
import torch                         # PyTorch 본체
import torch.nn as nn                # 신경망 부품
import torch.nn.functional as F      # relu 같은 함수
import field_net_v6_3 as M           # v6.3 파일 (노드 배치 함수, 회전 함수, 학습 함수, MLP)
from test_v6_3_efficiency import compare, table, loaders   # 시드 반복 실행, 정리 표, 데이터 불러오기 재사용
from test_v6_3_nodes import mlp_params, matching_mlp_width  # MLP 파라미터 계산, 크기 맞춘 MLP 폭 찾기

# --- 실험 설정 ---
N_NODES = 1280                       # 전체 노드 수 (원래 v6.3과 같음)
STEPS = 4                            # 퍼짐 횟수
DIMS = [4, 8, 16]                    # 시험할 차원 수 (3을 넣으면 3차원 회전 없음/있음 두 모델이 같이 돌아감)
DATASETS = ['MNIST', 'FashionMNIST'] # 시험할 데이터셋 (하나만 보려면 하나만 남기기)
SAVE_AS = 'result_dims_v6_3.txt'     # 마지막 정리 표를 저장할 파일 이름
# 시드 수는 test_v6_3_efficiency.py의 SEEDS를 따름 (기본 [0, 1, 2])


# ============================================================
# 1. D차원 공간에 노드 배치하기
# ============================================================
def sphere_surface(n, dim, radius, gen):
    # D차원 구 겉면에 점 n개를 무작위로 고르게 뿌림 (무작위 방향을 길이 1로 맞추면 겉면에 고르게 퍼짐)
    v = torch.randn(n, dim, generator=gen)          # 무작위 방향 (n x 차원)
    return v / v.norm(dim=1, keepdim=True) * radius # 길이를 radius로 맞춤 → 겉면 위의 점


def shell(n, dim, r_in, r_out, gen):
    # D차원 구에서 반지름 r_in ~ r_out 사이 껍질 안에 점 n개를 부피 기준으로 고르게 뿌림
    v = torch.randn(n, dim, generator=gen)          # 무작위 방향
    v = v / v.norm(dim=1, keepdim=True)             # 길이 1로 맞춤
    u = torch.rand(n, generator=gen)                # 0~1 무작위 수
    r = (r_in ** dim + (r_out ** dim - r_in ** dim) * u) ** (1 / dim)   # D차원에서 부피가 고르게 되는 반지름
    return v * r[:, None]                           # (n x 차원)


def build_nodes_nd(n, dim):
    # 겉면 20% / 중간 40% / 핵심 40%로 노드 배치. 3차원이면 원래 v6.3과 완전히 같은 배치를 씀
    n_surf, n_mid = n // 5, n * 2 // 5              # 영역별 노드 수
    n_core = n - n_surf - n_mid
    gen = torch.Generator().manual_seed(1234)       # 배치는 시드와 상관없이 항상 같게
    if dim == 3:                                    # 3차원이면
        surf = M.fibonacci_sphere(n_surf, 0.95)     # 원래 v6.3처럼 해바라기 배열 겉면
        mid = M.random_shell(n_mid, 0.5, 0.9, gen)  # 원래 v6.3 중간
        core = M.random_shell(n_core, 0.0, 0.5, gen)   # 원래 v6.3 핵심
    else:                                           # 다른 차원이면
        surf = sphere_surface(n_surf, dim, 0.95, gen)  # D차원 겉면
        mid = shell(n_mid, dim, 0.5, 0.9, gen)      # D차원 중간 껍질
        core = shell(n_core, dim, 0.0, 0.5, gen)    # D차원 핵심
    return torch.cat([surf, mid, core], dim=0), n_surf, n_mid   # (노드 x 차원), 겉면 수, 중간 수


def field_coverage(pos, n_surf, r0):
    # 장이 처음에 노드 하나에 "얼마나 많이 겹쳐 닿는지" 평균 (받는 신호 크기의 대략적인 척도)
    # 차원마다 이 값을 3차원과 맞춰 주면, 처음 시작할 때 신호 세기가 차원과 상관없이 비슷해짐 (실험 B의 교훈)
    gen = torch.Generator().manual_seed(99)                 # 측정용 무작위 수 (항상 같게)
    center = pos.clone()
    center[:n_surf] = pos[:n_surf] * 0.85                   # 모델과 같은 장 중심 시작 위치
    center = center + 0.1 * torch.randn(center.shape, generator=gen)   # 모델과 같은 정도로 흔듦
    d2 = (pos[None, :, :] - center[:, None, :]).pow(2).sum(-1)         # 장 중심과 모든 노드 사이 거리 제곱
    f = torch.exp(-0.5 * d2 / r0 ** 2) * (1 - torch.eye(pos.shape[0]))  # 장이 닿는 정도 (자기 자신 제외)
    return f.sum(0).mean().item()                           # 노드 하나가 받는 겹침 합의 평균


# ============================================================
# 2. D차원 구형 장 네트워크 (v6.3과 같은 구조, 공간 차원만 바뀜)
# ============================================================
class SphereFieldNetND(nn.Module):

    def __init__(self, dim=3, rotate=True, n=N_NODES, n_classes=10, steps=STEPS):
        super().__init__()
        self.dim, self.steps = dim, steps                       # 차원 수, 퍼짐 횟수
        self.rotate = rotate and dim == 3                       # 회전은 3차원일 때만 (다른 차원이면 자동으로 끔)
        pos, n_surf, n_mid = build_nodes_nd(n, dim)             # 노드 위치 (고정)
        self.register_buffer('pos', pos)                        # 학습 안 하는 값으로 저장
        self.n = n

        # --- 입력: 노드마다 이미지 위에 눈 덩어리 1개 (v6.2와 같음) ---
        ys, xs = torch.meshgrid(torch.arange(28), torch.arange(28), indexing='ij')   # 28x28 격자
        pix = torch.stack([(xs.flatten().float() - 13.5) / 13.5,
                           (ys.flatten().float() - 13.5) / 13.5], dim=1)            # 픽셀 좌표 (-1~1)
        self.register_buffer('pix', pix)
        # 눈 덩어리 시작 위치 = 노드 위치의 앞 두 좌표. 차원이 높으면 한 좌표의 퍼짐이 작아져서 √(차원/3)배로 넓혀 줌
        start = (pos[:, :2] * math.sqrt(dim / 3) / 0.95).clamp(-0.9, 0.9)
        self.eye_c = nn.Parameter(start + 0.05 * torch.randn(n, 2))          # 눈 덩어리 중심
        self.eye_r = nn.Parameter(math.log(0.15) + 0.2 * torch.randn(n, 2))  # 가로/세로 반경(log)
        self.eye_ang = nn.Parameter(torch.rand(n) * math.pi)                 # 회전 각도
        self.eye_amp = nn.Parameter(torch.randn(n) * 0.5)                    # 세기

        # --- 장의 시작 위치: 겉면 노드는 안쪽을 비추게 ---
        base = pos.clone()
        base[:n_surf] = pos[:n_surf] * 0.85                     # 겉면 노드의 장 중심을 안쪽으로 살짝
        r0 = 0.25 * math.sqrt(dim / 3)                          # 시작 반경: 차원이 높을수록 키움 (3차원 = 0.25)

        # --- 노드마다 갖는 장 (모두 학습됨) ---
        self.c_exc = nn.Parameter(base + 0.1 * torch.randn(n, dim))          # 흥분 장 중심 (차원 수만큼 좌표)
        self.c_inh = nn.Parameter(base + 0.1 * torch.randn(n, dim))          # 억제 장 중심
        self.r_exc = nn.Parameter(torch.full((n, dim), math.log(r0)))        # 흥분 장 축별 반경(log)
        self.r_inh = nn.Parameter(torch.full((n, dim), math.log(r0 * 1.6)))  # 억제 장은 1.6배 넓게
        if self.rotate:                                                      # 3차원 + 회전 켬일 때만
            self.quat = nn.Parameter(torch.tensor([1.0, 0, 0, 0]).repeat(n, 1) + 0.1 * torch.randn(n, 4))  # 장의 회전
        self.a_exc = nn.Parameter(torch.full((n,), math.log(0.15)))          # 흥분 세기(log)
        self.a_inh = nn.Parameter(torch.full((n,), math.log(0.04)))          # 억제 세기(log)
        if dim != 3:                                                         # 3차원이 아니면 시작 세기를 3차원과 맞춤
            pos3, s3, _ = build_nodes_nd(n, 3)                               # 비교용 3차원 배치
            ratio = field_coverage(pos3, s3, 0.25) / field_coverage(pos, n_surf, r0)   # 3차원 겹침 ÷ 이 차원 겹침
            with torch.no_grad():                                            # 시작값을 직접 고치는 거라 기울기 계산 끔
                self.a_exc += math.log(ratio)                                # 흥분 세기 x 비율 (log라서 더하기)
                self.a_inh += math.log(ratio)                                # 억제 세기도 똑같이

        # --- 증폭률, 기본값, 휴식기 (v6.3과 같음) ---
        g0 = torch.full((n,), 0.9)                              # 겉면, 중간: 0.9배
        g0[n_surf + n_mid:] = 1.0                               # 핵심: 1.0배
        self.gain_raw = nn.Parameter(torch.log(g0 / (2 - g0)))  # 증폭률 = 2 x 시그모이드(이 값)
        self.bias = nn.Parameter(torch.zeros(n))                # 노드마다 기본값
        self.brake_raw = nn.Parameter(torch.full((n,), math.log(4.0)))   # 브레이크 세기(log)
        self.recover_raw = nn.Parameter(torch.zeros(n))         # 피로 유지 비율 = 시그모이드(이 값)

        self.readout = nn.Linear(n, n_classes)                  # 구 전체 노드 → 답 10개
        self.register_buffer('no_self', 1 - torch.eye(n))       # 자기 자신과의 연결은 없앰

    def field(self, center, log_r, shrink):
        # 모든 (보내는 노드 i, 받는 노드 j)에 대해: j의 위치가 i의 장 안에 얼마나 들어가 있나 (0~1)
        diff = self.pos[None, :, :] - center[:, None, :]        # 받는 노드 위치 - 장 중심: (n x n x 차원)
        if self.rotate:                                         # 3차원 + 회전이면
            rot = M.quat_to_matrix(self.quat)                   # 노드마다 회전 행렬
            diff = torch.einsum('ikl,ijk->ijl', rot, diff)      # 장의 회전 방향 기준 좌표로 바꿈
        r = torch.exp(log_r.clamp(math.log(0.03), math.log(1.5 * math.sqrt(self.dim / 3)))) * shrink   # 축별 반경 (범위 제한도 차원에 맞춤)
        return torch.exp(-0.5 * (diff / r[:, None, :]).pow(2).sum(-1))   # 타원체 가우시안 (n x n)

    def weight(self, shrink=1.0):
        # 노드 i → 노드 j 연결 세기 표 (n x n) = 흥분 장 - 억제 장
        w = torch.exp(self.a_exc)[:, None] * self.field(self.c_exc, self.r_exc, shrink) \
          - torch.exp(self.a_inh)[:, None] * self.field(self.c_inh, self.r_inh, shrink)
        return w * self.no_self                                 # 자기 연결 제거

    def forward(self, x, record=False):
        # v6.3과 완전히 같은 흐름 (M.SphereFieldNet의 eye_weight를 그대로 빌려 씀)
        b = x.shape[0]
        x = x.flatten(1)                                        # (이미지 수 x 784)
        w_wide, w_narrow = self.weight(1.0), self.weight(0.5)   # 넓은 장, 좁은 장
        gain = 2 * torch.sigmoid(self.gain_raw)                 # 증폭률 (0~2)
        drive = x @ M.SphereFieldNet.eye_weight(self)           # 눈 덩어리로 이미지를 받음 (v6.3과 같은 계산)
        brake = torch.exp(self.brake_raw)                       # 브레이크 세기
        keep = torch.sigmoid(self.recover_raw)                  # 피로 유지 비율
        s = torch.zeros(b, self.n, device=x.device)             # 노드 상태
        tired = torch.zeros(b, self.n, device=x.device)         # 피로도
        all_sum = torch.zeros(b, self.n, device=x.device)       # 걸음별 상태 합
        history = []
        for t in range(self.steps):                             # 신호가 퍼지는 반복
            mix = tired / (1 + tired)                           # 피로할수록 좁은 장을 많이 씀
            spread = (s * (1 - mix)) @ w_wide + (s * mix) @ w_narrow   # 이웃에게서 받는 신호
            u = gain * spread + drive + self.bias - brake * tired      # 받은 신호 x 증폭 + 입력 + 기본값 - 피로 브레이크
            s = torch.tanh(F.relu(u))                           # 0~1로 켜짐 정도 결정
            tired = keep * tired + s                            # 피로도 갱신
            all_sum = all_sum + s                               # 걸음별 상태 모으기
            if record:
                history.append(s.detach())
        out = self.readout(all_sum / self.steps)                # 구 전체의 걸음 평균 상태에서 답
        return (out, history) if record else out


# ============================================================
# 3. 실행
# ============================================================
def main():
    tables = []                                                 # 마지막에 보여 줄 표들
    for ds in DATASETS:                                         # 데이터셋 하나씩
        print(f'===== {ds}: 차원별 비교 =====\n')
        train, test = loaders(ds)                               # 데이터 불러오기
        res = []                                                # 이 데이터셋 결과 목록
        compare(res, 'MLP h=61', lambda: M.small_mlp(61), train, test)   # 기준: 원래 v6.3과 같은 크기 MLP
        big = max(DIMS)                                         # 가장 높은 차원
        h_big = matching_mlp_width((22 + 4 * big) * N_NODES + 10)   # 그 차원 구와 파라미터 수를 맞춘 MLP 폭
        if h_big != 61:                                         # 크기가 다르면 그 MLP도 같이 돌림 (공정 비교용)
            compare(res, f'MLP h={h_big}', lambda: M.small_mlp(h_big), train, test)
        for d in DIMS:                                          # 차원 하나씩
            if d == 3:                                          # 3차원은 회전 없음/있음 둘 다
                compare(res, '3차원 회전 없음', lambda: SphereFieldNetND(3, rotate=False), train, test)
                compare(res, '3차원 회전 있음 (원래 v6.3)', lambda: SphereFieldNetND(3, rotate=True), train, test)
            else:
                compare(res, f'{d}차원', lambda d=d: SphereFieldNetND(d), train, test)
        ref = '참고: 원래 3차원 v6.3 (MNIST) 평균 0.9744, 범위 0.9722~0.9756' \
              if ds == 'MNIST' else '참고: 원래 3차원 v6.3 (Fashion) 평균 0.8584, 범위 0.8564~0.8615'
        tables.append(table(f'{ds} 차원별 비교 (노드 {N_NODES:,}개, 퍼짐 {STEPS}번)', res, 'MLP h=61',
                            ['3차원이 아닌 모델은 장 회전 없음, 시작 반경 = 0.25 x √(차원/3), 시작 세기는 3차원과 같은 신호 크기로 맞춤',
                             '파라미터가 차원마다 다름: 노드 하나당 좌표/반경이 차원 수만큼 늘어남',
                             f'MLP h={matching_mlp_width((22 + 4 * max(DIMS)) * N_NODES + 10)}은 가장 높은 차원 구와 파라미터 수를 맞춘 MLP',
                             '볼 점: 차원이 오를수록 정확도가 오르는지 (특히 Fashion), 커진 파라미터만큼 MLP보다 나은지',
                             ref]))

    text = '\n\n'.join(tables)                                  # 표들을 빈 줄로 이어 붙임
    print('\n' + text)                                          # 화면에 출력
    with open(SAVE_AS, 'w', encoding='utf-8') as f:             # 파일로 저장
        f.write(text + '\n')
    print(f' → 이 표들을 {SAVE_AS} 파일에도 저장했어요.')


if __name__ == '__main__':
    main()
