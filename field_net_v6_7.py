# ============================================================
# 구형 장 네트워크 v6.7 = v6.6 + 가까운 이웃만 계산하는 장 + 입구 비상구
#
# 지금까지 정리 (results/ 폴더 기준)
#   - v6.6 (흥분:억제 = 8:2, 12걸음, 즉시 학습): MNIST 0.9767 / Fashion 0.8585, 파라미터 43,542개
#   - 남은 문제 두 가지
#     1. 느림: 모든 노드 쌍(N²)의 장을 계산 → 같은 크기 MLP보다 약 3배 느리고, 큰 구(2,560개 이상)는 부담
#     2. Fashion 86% 벽: 줄무늬 눈, 4/8/16차원, 흐름, 데일의 원리 모두 효과 없음
#
# v6.7에서 바뀐 점 (둘 다 켜고 끌 수 있음. 둘 다 끄면 v6.6과 똑같은 모델)
#   1. 가까운 이웃만 계산 (local_k): 노드마다 "장 중심에서 가장 가까운 노드 K개"에만 장을 계산
#      - 장 계산이 N x N x 3에서 N x K x 3으로 줄어듦 (1,280개, K=128이면 10분의 1)
#      - 이웃은 장 중심이 움직이면 매번 다시 고름 (거리 계산만 하고 기울기는 안 씀 → 가벼움)
#      - 계산한 값은 N x N 표에 끼워 넣고 행렬 곱은 그대로 함 (GPU에서 행렬 곱은 빠름)
#      - 대가: K개 밖에 있는 노드에는 장이 닿아도 0으로 잘림. 얼마나 잘리는지는 coverage()로 확인
#   2. 입구 비상구 (escape_rank): v5의 비상구를 구의 눈에 붙임
#      - 눈 입력 = 눈 덩어리(가정: 가까운 픽셀끼리 매끄럽게) + 작은 자유 보정 U·V (시작값 0)
#      - Fashion 벽의 남은 후보: 노드 하나가 덩어리 하나로만 이미지를 봐서 옷의 세밀한 무늬를 못 봄
#        → 가정이 틀렸다면 학습이 알아서 자유 보정 쪽을 키울 것 (학습 후 크기로 확인 가능)
#      - 랭크 4면 784x4 + 4x1280 = 8,256개 추가 → 51,798개 (v6.5의 52,502개보다 적음)
#
# 시작값: 새 숫자는 v6.6을 다 만든 "뒤에" 만들어서, 같은 시드면 v6.6 부분의 시작값이 똑같음
#         비상구 V가 0에서 시작하므로 처음 출력도 v6.6과 같음
# replay.py에서 VERSION = 'v6_7', STEPS = 12로 바꾸면 3D 재생도 됨
#
# 실행: field_net_v6_6.py, field_net_v6_5.py, field_net_v6_4.py, field_net_v6_3.py, test_v6_3_flow.py,
#       test_v6_3_nodes.py, test_v6_3_efficiency.py와 같은 폴더에서  python field_net_v6_7.py
#   → 1) 속도 비교 (학습 없이 금방 끝남): 노드 1,280 / 2,560 / 5,120개에서 전부 계산 vs 가까운 이웃만
#     2) 정확도 비교: MNIST, Fashion-MNIST에서 MLP / v6.6 / 이웃만 / 비상구 / 둘 다
# ============================================================

import math                          # 제곱근, 로그
import time                          # 속도 재기
import torch                         # PyTorch 본체
import torch.nn as nn                # 신경망 부품
import torch.nn.functional as F      # 손실 함수
import field_net_v6_6 as D           # v6.6 (이걸 물려받음)

M = D.P.V.M                          # v6.3 파일 (노드 배치, 회전 함수, 노드 수 설정이 들어 있음)
run = D.run                          # 학습 함수 (replay.py가 이 이름으로 씀)
small_mlp = D.small_mlp              # 비교용 MLP
N_SURF, N_MID = D.N_SURF, D.N_MID    # 영역 나누는 노드 수 (replay.py가 씀)
STEPS = 12                           # 기본 걸음 수 (v6.5부터 즉시 학습이라 길어도 안 무너짐)
LOCAL_K = 128                        # 가까운 이웃 수 기본값 (노드 1,280개의 10%)
ESCAPE_RANK = 4                      # 입구 비상구 크기 기본값


class SphereFieldNet(D.SphereFieldNet):

    def __init__(self, n_classes=10, steps=STEPS, inh_ratio=0.2, local_k=None, escape_rank=0, **kw):
        super().__init__(n_classes=n_classes, steps=steps, inh_ratio=inh_ratio, **kw)   # v6.6 그대로 만들기
        # --- 1. 가까운 이웃만 계산 ---
        self.local_k = None if local_k is None else min(local_k, self.n - 1)   # None이면 전부 계산 (= v6.6)
        # --- 2. 입구 비상구: (784 x 랭크) x (랭크 x 노드 수) ---
        self.escape_rank = escape_rank
        if escape_rank:
            self.esc_U = nn.Parameter(torch.randn(784, escape_rank) / math.sqrt(784))   # 앞쪽: 작은 무작위 값
            self.esc_V = nn.Parameter(torch.zeros(escape_rank, self.n))                 # 뒤쪽: 0 → 처음엔 보정이 정확히 0

    # ---------- 입구 ----------
    def eye_weight(self):
        w = super().eye_weight()                             # v6.4의 줄무늬 눈 덩어리 (784 x 노드 수)
        if self.escape_rank:
            w = w + self.esc_U @ self.esc_V                  # + 자유 보정 (가정이 틀린 만큼 학습이 키움)
        return w

    # ---------- 가까운 이웃 장 ----------
    def neighbors(self, center):
        # 노드마다 장 중심에서 가장 가까운 노드 K개의 번호 (자기 자신은 뺌). 고르는 데는 기울기가 필요 없음
        with torch.no_grad():
            d = torch.cdist(center, self.pos)                # 장 중심 ↔ 모든 노드 거리 (n x n), 숫자 1개씩이라 가벼움
            d.fill_diagonal_(float('inf'))                   # 자기 자신은 절대 안 고르게
            return d.topk(self.local_k, dim=1, largest=False).indices   # (n x K)

    def field_local(self, center, log_r, rot, shrink, idx):
        # v6.3의 field와 같은 타원체 가우시안인데, 받는 노드를 K개만 봄 → (n x K)
        diff = self.pos[idx] - center[:, None, :]            # 이웃 위치 - 장 중심 (n x K x 3)
        local = torch.einsum('ikl,ijk->ijl', rot, diff)      # 장의 회전 방향 기준 좌표로
        r = torch.exp(log_r.clamp(math.log(0.03), math.log(1.5))) * shrink   # 축별 반경 x 배율
        return torch.exp(-0.5 * (local / r[:, None, :]).pow(2).sum(-1))

    def weight(self, shrink=1.0):
        if self.local_k is None:                             # 전부 계산: v6.6과 같음
            return super().weight(shrink)
        rot = M.quat_to_matrix(self.quat)                    # 장의 회전 방향
        zero = torch.zeros(self.n, self.n, device=self.pos.device)   # 연결 세기 표 (안 고른 자리는 0)
        idx = self.neighbors(self.c_exc)                     # 첫 번째 장의 이웃
        f = self.field_local(self.c_exc, self.r_exc, rot, shrink, idx)   # (n x K)
        if self.inh_ratio is not None:                       # 데일의 원리: 노드마다 장 하나 (부호로 흥분/억제)
            w = (self.sign * torch.exp(self.a_exc))[:, None] * f
            return zero.scatter(1, idx, w)                   # 고른 자리에만 끼워 넣음 (자기 자신은 애초에 안 고름)
        # 안 나눴으면: 흥분 장 - 억제 장, 이웃은 장 중심마다 따로
        w = zero.scatter_add(1, idx, torch.exp(self.a_exc)[:, None] * f)
        idx_i = self.neighbors(self.c_inh)
        f_i = self.field_local(self.c_inh, self.r_inh, rot, shrink, idx_i)
        return w.scatter_add(1, idx_i, -torch.exp(self.a_inh)[:, None] * f_i)

    # ---------- 진단 ----------
    def coverage(self, shrink=1.0):
        # 가까운 이웃만 계산했을 때, 전부 계산한 장의 세기(절댓값 합) 중 몇 %를 담고 있나 (1이면 잘린 것 없음)
        with torch.no_grad():
            k, self.local_k = self.local_k, None
            full = self.weight(shrink).abs().sum()           # 전부 계산
            self.local_k = k
            part = self.weight(shrink).abs().sum()           # 이웃만
        return (part / full).item()

    def escape_share(self):
        # 학습 후 입구에서 자유 보정이 차지하는 비율 (클수록 "덩어리 눈 가정이 안 맞았다")
        if not self.escape_rank:
            return 0.0
        with torch.no_grad():
            blob = super().eye_weight().norm()               # 눈 덩어리 부분 크기
            esc = (self.esc_U @ self.esc_V).norm()           # 자유 보정 부분 크기
        return (esc / (blob + esc)).item()


def make_sphere(n_total, **kw):
    # 노드 수가 다른 v6.7 만들기 (영역 비율 겉면 20% / 중간 40% / 핵심 40%은 원래와 같음)
    # 노드가 많으면 받는 신호 합이 커지니까, 효율 실험 B처럼 장 시작 세기를 1,280 / 노드 수 배로 줄임
    M.N_SURF, M.N_MID = n_total // 5, n_total * 2 // 5
    M.N_CORE = n_total - M.N_SURF - M.N_MID
    try:
        model = SphereFieldNet(**kw)
    finally:
        M.N_SURF, M.N_MID, M.N_CORE = 256, 512, 512          # 다음 모델에 영향 없게 원래대로
    with torch.no_grad():
        model.a_exc += math.log(1280 / n_total)              # 세기(log)에 더하기 = 실제 세기에 비율 곱하기
    return model


# ============================================================
# 1. 속도 비교 (학습 없이, 한 묶음 순전파 + 역전파 시간)
# ============================================================
def time_one(model, x, y, repeat):
    # 순전파 + 역전파 한 번에 걸리는 평균 시간 (첫 번은 준비 운동이라 뺌)
    dev = x.device.type
    for i in range(repeat + 1):
        if i == 1:
            if dev == 'cuda':
                torch.cuda.synchronize()
            t0 = time.time()
        F.cross_entropy(model(x), y).backward()
    if dev == 'cuda':
        torch.cuda.synchronize()
    return (time.time() - t0) / repeat


def speed_test(node_counts=(1280, 2560, 5120), ks=(128, 256), batch=128, repeat=3):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    lines = [f'속도 비교 ({dev}, 이미지 {batch}장 한 묶음 순전파 + 역전파, {STEPS}걸음, 즉시 학습, {repeat}번 평균)',
             '노드 수 | 이웃 수   | 1묶음 시간 | 빨라진 배수 | 장 세기 담은 비율 (넓은 장 / 좁은 장)']
    x = torch.rand(batch, 1, 28, 28, device=dev)             # 가짜 이미지 (속도만 재니까 내용은 상관없음)
    y = torch.randint(0, 10, (batch,), device=dev)
    for n in node_counts:
        full = None                                          # 전부 계산했을 때 시간 (배수 계산용)
        for k in (None, *ks):
            torch.manual_seed(0)
            name = '전부' if k is None else f'{k}개'
            try:
                model = make_sphere(n, local_k=k).to(dev)
                t = time_one(model, x, y, repeat)
            except torch.cuda.OutOfMemoryError:              # 메모리가 모자라면 그 줄만 건너뜀
                torch.cuda.empty_cache()
                lines.append(f'{n:>6,} | {M.pad(name, 8)} | 메모리 부족')
                continue
            if k is None:
                full = t
            ratio = '-' if k is None or full is None else f'{full / t:.1f}배'
            cov = '1.00 / 1.00' if k is None else f'{model.coverage(1.0):.2f} / {model.coverage(0.5):.2f}'
            lines.append(f'{n:>6,} | {M.pad(name, 8)} | {t:>8.3f}초 | {ratio:>10} | {cov}')
            model = None
    lines.append('* "장 세기 담은 비율"은 학습 전 시작값 기준. 1보다 작은 만큼 K개 밖의 연결이 잘린 것')
    return '\n'.join(lines)


# ============================================================
# 2. 실행
# ============================================================
if __name__ == '__main__':
    from test_v6_3_efficiency import compare, table, loaders   # 시드 반복 실행, 정리 표, 데이터 불러오기

    DATASETS = ['MNIST', 'FashionMNIST']                     # 하나만 보려면 하나만 남기기
    RUN_SPEED, RUN_ACC = True, True                          # 속도 비교 / 정확도 비교 켜기·끄기
    BASE = 'v6.6 (8:2, 12걸음)'                               # 비교 기준 이름

    texts = []
    if RUN_SPEED:
        print('===== 속도 비교 =====\n')
        texts.append(speed_test())
        print(texts[-1] + '\n')

    if RUN_ACC:
        for ds in DATASETS:
            print(f'===== {ds} =====\n')
            train, test = loaders(ds)
            res = []
            compare(res, 'MLP h=61', lambda: small_mlp(61), train, test)
            compare(res, BASE, lambda: SphereFieldNet(), train, test)
            compare(res, '이웃 128개만', lambda: SphereFieldNet(local_k=128), train, test)
            compare(res, '이웃 256개만', lambda: SphereFieldNet(local_k=256), train, test)
            compare(res, f'입구 비상구 r={ESCAPE_RANK}', lambda: SphereFieldNet(escape_rank=ESCAPE_RANK), train, test)
            compare(res, f'이웃만 + 비상구', lambda: SphereFieldNet(local_k=LOCAL_K, escape_rank=ESCAPE_RANK), train, test)
            texts.append(table(f'{ds}: v6.7 비교 (노드 1,280개, 12걸음, 즉시 학습, 흥분:억제 8:2)', res, BASE,
                               ['기준 = v6.6 (v6.7의 두 기능을 모두 끈 것과 같음)',
                                '이웃만 = 장 중심에서 가까운 노드 K개에만 장 계산 → 비김이면 "잘라도 된다" = 큰 구로 갈 수 있음',
                                '  (학습 전 넓은 장 세기 중 담는 비율: K=128 약 51%, K=256 약 72% / 좁은 장은 88%, 97%)',
                                f'이웃만 + 비상구는 K={LOCAL_K}',
                                f'비상구 = 눈 덩어리 + 랭크 {ESCAPE_RANK} 자유 보정 (파라미터 51,798개, MLP h=61은 48,505개)',
                                '볼 점: Fashion에서 비상구가 86% 벽을 넘는지 (넘으면 벽의 원인 = 덩어리 눈 가정)',
                                '참고 (지난 실험): MLP h=61 MNIST 0.9683, Fashion 0.8601 / v6.6 8:2 MNIST 0.9767, Fashion 0.8585']))
    text = '\n\n'.join(texts)
    print('\n' + text)
    with open('result_v6_7.txt', 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print(' → 이 표들을 result_v6_7.txt 파일에도 저장했어요.')
