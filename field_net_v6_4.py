# ============================================================
# 구형 장 네트워크 v6.4
#
# v6.3에서 바뀐 점 (모두 켜고 끌 수 있음)
#   1. 줄무늬 눈 (가보르): 눈 덩어리에 물결 무늬를 곱함 → 덩어리 안에 +와 - 부분이 생겨서
#      "여기는 밝고 저기는 어둡다" 같은 경계, 줄무늬, 질감을 볼 수 있음
#      (지금까지 눈은 덩어리 전체가 한 부호라 동네 평균 밝기만 봤음 → Fashion에서 진 유력한 원인)
#      처음엔 물결 간격이 아주 넓어서 거의 원래 덩어리와 같고, 필요하면 학습으로 촘촘해짐
#   2. 이전 상태 일부 유지: 매 걸음 상태를 통째로 바꾸지 않고 이전 상태를 조금 남김
#      (뇌세포 막전위가 서서히 변하는 것처럼. 걸음이 길어질 때 학습 신호가 덜 흐려지길 기대)
#      남기는 비율은 노드마다 학습 (처음 약 27%)
#   3. 걸음별 가중치: 모든 걸음을 똑같이 평균 내지 않고, 어느 걸음을 얼마나 볼지 학습 (처음엔 똑같이)
#   4. 흐름 (선택, 기본은 꺼짐): 흐름 실험에서 강한 흐름이 4걸음에서 시드 3개 모두 조금씩 높았지만
#      (0.9744 → 0.9758, 범위는 겹침) 학습이 약 3.5배 느려서 기본은 끔. FLOW='fixed'로 켤 수 있음
#
# 모든 새 기능을 끄면 원래 v6.3과 똑같은 모델이 만들어짐 (같은 시드면 같은 시작값)
# replay.py에서 VERSION = 'v6_4'로 바꾸면 3D 재생도 그대로 됨
#
# 실행: field_net_v6_3.py, test_v6_3_flow.py, test_v6_3_nodes.py, test_v6_3_efficiency.py와 같은 폴더에서
#       python field_net_v6_4.py
#   → MNIST, Fashion-MNIST에서 MLP / v6.3 / v6.4 / v6.4(덩어리 눈) / v6.4 12걸음을 비교하고 마지막에 표로 정리
# ============================================================

import math                          # 원주율, 로그
import torch                         # PyTorch 본체
import torch.nn as nn                # 신경망 부품
import torch.nn.functional as F      # relu, softmax 등
import field_net_v6_3 as M           # v6.3 (노드 배치, 학습 함수 등)
from test_v6_3_flow import SphereFlow   # 흐름 기능이 들어 있는 v6.3 (이걸 물려받음)

run = M.run                          # 학습 함수는 v6.3과 같음 (replay.py가 이 이름으로 씀)
small_mlp = M.small_mlp              # 비교용 MLP
N_SURF, N_MID = M.N_SURF, M.N_MID    # 영역 나누는 노드 수 (replay.py가 씀)

STEPS = 4                            # 기본 퍼짐 횟수 (v6.3에서 가장 좋았던 4번)
FLOW = 'none'                        # 흐름: 'none'(끔) 또는 'fixed'(강한 고정 흐름)


class SphereFieldNet(SphereFlow):

    def __init__(self, n_classes=10, steps=STEPS, gabor=True, leak=True, step_weights=True, flow=FLOW):
        super().__init__(steps=steps, flow=flow, omega=0.4)   # v6.3 + 흐름 기능 (흐름 'none'이면 v6.3과 같음)
        self.gabor, self.leak, self.step_weights = gabor, leak, step_weights   # 새 기능 켜짐 여부
        n = self.n                                           # 노드 수 (1,280)
        # --- 1. 줄무늬 눈: 물결 간격과 시작 위치 (노드당 2개) ---
        self.eye_freq = nn.Parameter(torch.full((n,), math.log(0.5)))   # 물결 촘촘함(log). 0.5 = 이미지 폭에 물결 1번 → 처음엔 거의 덩어리
        self.eye_phase = nn.Parameter(torch.zeros(n))        # 물결 시작 위치 (0이면 가운데가 +)
        # --- 2. 이전 상태 유지 비율 (노드당 1개) ---
        self.hold_raw = nn.Parameter(torch.full((n,), -1.0)) # 시그모이드(-1) ≈ 0.27 → 이전 상태 27% 유지
        # --- 3. 걸음별 가중치 (걸음 수만큼) ---
        self.step_w = nn.Parameter(torch.zeros(steps))       # 0이면 모든 걸음을 똑같이 봄 (= v6.3의 평균)

    def eye_weight(self):
        # 픽셀 784개 → 노드 1,280개 입력 연결 세기 (784 x 1280)
        r2 = torch.exp(2 * self.eye_r.clamp(math.log(0.03), math.log(1.0)))   # 덩어리 반경 제곱
        dx = self.pix[:, 0, None] - self.eye_c[None, :, 0]   # 픽셀과 덩어리 중심의 x 차이
        dy = self.pix[:, 1, None] - self.eye_c[None, :, 1]   # y 차이
        cos, sin = torch.cos(self.eye_ang), torch.sin(self.eye_ang)   # 덩어리 회전
        u = cos * dx + sin * dy                              # 덩어리 긴 축 방향 거리
        v = -sin * dx + cos * dy                             # 짧은 축 방향 거리
        g = torch.exp(-(u.pow(2) / (2 * r2[:, 0]) + v.pow(2) / (2 * r2[:, 1])))   # 종 모양 덩어리
        if self.gabor:                                       # 줄무늬 눈이면
            freq = torch.exp(self.eye_freq.clamp(math.log(0.1), math.log(6.0)))  # 물결 촘촘함 (6 = 픽셀 2칸마다 한 번이 한계)
            g = g * torch.cos(2 * math.pi * freq * u + self.eye_phase)   # 덩어리 x 물결 → +, - 줄무늬가 생김
        return g * self.eye_amp                              # 세기 곱하기

    def forward(self, x, record=False):
        b = x.shape[0]
        x = x.flatten(1)                                     # (이미지 수 x 784)
        gain = 2 * torch.sigmoid(self.gain_raw)              # 증폭률 (0~2)
        drive = x @ self.eye_weight()                        # 눈으로 받은 입력
        brake = torch.exp(self.brake_raw)                    # 브레이크 세기
        keep = torch.sigmoid(self.recover_raw)               # 피로 유지 비율
        hold = torch.sigmoid(self.hold_raw)                  # 이전 상태 유지 비율
        if self.flow == 'none':                              # 흐름이 없으면 연결 세기는 한 번만 계산
            w_wide, w_narrow = self.weight(1.0), self.weight(0.5)
        s = torch.zeros(b, self.n, device=x.device)          # 노드 상태
        tired = torch.zeros(b, self.n, device=x.device)      # 피로도
        states = []                                          # 걸음별 상태
        for t in range(self.steps):
            if self.flow != 'none':                          # 흐름이 있으면 걸음마다 노드가 돈 만큼 새로 계산
                theta = self.speed * t
                delta = theta[None, :] - theta[:, None]
                w_wide, w_narrow = self.weight_flow(1.0, delta), self.weight_flow(0.5, delta)
            mix = tired / (1 + tired)                        # 피곤할수록 좁은 장
            spread = (s * (1 - mix)) @ w_wide + (s * mix) @ w_narrow   # 이웃에게서 받은 신호
            u = gain * spread + drive + self.bias - brake * tired      # 받은 신호 x 증폭 + 입력 + 기본값 - 피로 브레이크
            fire = torch.tanh(F.relu(u))                     # 이번 걸음에 새로 켜지는 정도 (0~1)
            s = hold * s + (1 - hold) * fire if self.leak else fire   # 이전 상태를 일부 남기고 섞음 (끄면 v6.3처럼 통째로 바뀜)
            tired = keep * tired + fire                      # 피로는 새로 켜진 만큼 쌓임
            states.append(s)
        stack = torch.stack(states)                          # (걸음 x 이미지 수 x 노드 수)
        if self.step_weights:                                # 걸음별 가중치로 섞어서 읽기
            w = torch.softmax(self.step_w, 0)                # 합이 1인 걸음별 비중
            avg = (w[:, None, None] * stack).sum(0)
        else:                                                # 끄면 v6.3처럼 똑같이 평균
            avg = stack.mean(0)
        out = self.readout(avg)                              # 구 전체 상태에서 답
        return (out, [s.detach() for s in states]) if record else out


# ============================================================
# 실행: v6.4 비교 실험
# ============================================================
if __name__ == '__main__':
    from test_v6_3_efficiency import compare, table, loaders   # 시드 반복 실행, 정리 표, 데이터 불러오기

    tables = []
    for ds in ['MNIST', 'FashionMNIST']:                     # 숫자, 옷 사진 둘 다
        print(f'===== {ds} =====\n')
        train, test = loaders(ds)
        res = []
        compare(res, 'MLP h=61', lambda: small_mlp(61), train, test)
        compare(res, 'v6.3 (4걸음)', lambda: SphereFieldNet(steps=4, gabor=False, leak=False, step_weights=False), train, test)
        compare(res, 'v6.4 (4걸음)', lambda: SphereFieldNet(steps=4), train, test)
        compare(res, 'v6.4 덩어리 눈 (4걸음)', lambda: SphereFieldNet(steps=4, gabor=False), train, test)
        compare(res, 'v6.4 (12걸음)', lambda: SphereFieldNet(steps=12), train, test)
        ref = '참고: 지난 실험 v6.3 12걸음 0.9588' if ds == 'MNIST' else '참고: 지난 실험 v6.3 Fashion 0.8584'
        tables.append(table(f'{ds}: v6.4 비교 (노드 1,280개)', res, 'MLP h=61',
                            ['v6.4 = 줄무늬 눈 + 이전 상태 일부 유지 + 걸음별 가중치',
                             'v6.4 덩어리 눈 = 줄무늬 눈만 끈 것 → v6.4와 차이가 줄무늬 눈의 효과',
                             '볼 점: Fashion에서 줄무늬 눈이 효과 있는지, 12걸음에서 덜 무너지는지',
                             ref]))
    text = '\n\n'.join(tables)
    print('\n' + text)
    with open('result_v6_4.txt', 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print(' → 이 표들을 result_v6_4.txt 파일에도 저장했어요.')
