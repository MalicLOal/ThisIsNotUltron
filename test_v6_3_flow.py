# ============================================================
# 흐름 실험: 구 안에 지구 대기처럼 "흐름"을 만들어 노드가 걸음마다 조금씩 움직이게 하면?
#
# 생각: 지금은 노드 자리가 고정이라, 같은 노드가 같은 이웃에게서 비슷한 신호만 계속 받음
#       → 상태가 한쪽으로 쏠리고 노드끼리 닮아 감 (걸음이 길면 무너지는 원인 후보 중 하나)
#       → 구 안에 흐름을 두면 걸음마다 이웃이 바뀌어서, 신호가 섞이고 더 멀리 퍼지지 않을까?
#
# 흐름 모양: z축을 중심으로 도는 소용돌이. 안쪽일수록 빨리 돌고 겉면은 거의 안 움직임
#   → 껍질마다 도는 속도가 달라서, 서로 미끄러지며 이웃이 바뀜 (같은 속도로 돌면 이웃이 안 바뀜)
#   → 노드가 움직이면 그 노드의 장도 같이 따라 움직임 (장은 노드 몸에 붙어 있음)
#   → 흐름은 무작위가 아니라 정해진 규칙: 같은 그림을 넣으면 매번 같은 답이 나와야 학습이 됨
#
# 비교하는 모델 (걸음 수마다)
#   MLP h=61 (기준) / 흐름 없음 (= 원래 v6.3) / 약한 고정 흐름 / 강한 고정 흐름 / 학습하는 흐름
#   - 학습하는 흐름: 노드마다 도는 속도와 방향(+면 반시계, -면 시계)을 학습으로 정함 (약한 흐름에서 시작)
# 걸음 수: 4걸음(지금 최고), 12걸음(무너졌던 곳)
#
# 실행: field_net_v6_3.py, test_v6_3_nodes.py, test_v6_3_efficiency.py와 같은 폴더에서
#       python test_v6_3_flow.py
# 주의: 흐름이 있으면 걸음마다 연결 세기를 새로 계산해서, 흐름 없는 모델보다 느리고 GPU 메모리를 많이 씀
#       (메모리가 모자라면 그 모델만 건너뜀)
# ============================================================

import math                          # 원주율
import torch                         # PyTorch 본체
import torch.nn as nn                # 신경망 부품
import torch.nn.functional as F      # relu 등
import field_net_v6_3 as M           # v6.3 모델 (물려받아서 흐름만 추가)
from test_v6_3_efficiency import compare, table, loaders   # 시드 반복 실행, 정리 표, 데이터 불러오기 재사용

# --- 실험 설정 ---
STEPS_LIST = [4, 12]                 # 비교할 걸음 수
DATASETS = ['MNIST']                 # ['MNIST', 'FashionMNIST']로 바꾸면 둘 다
WEAK, STRONG = 0.15, 0.4             # 흐름 세기: 핵심(가운데)이 한 걸음에 도는 각도 (라디안. 0.15 ≈ 9도, 0.4 ≈ 23도)
SAVE_AS = 'result_flow_v6_3.txt'     # 마지막 정리 표 저장 파일


class SphereFlow(M.SphereFieldNet):
    # v6.3 모델을 그대로 물려받고, 걸음마다 노드가 소용돌이를 따라 도는 기능만 추가

    def __init__(self, steps, flow='none', omega=WEAK):
        super().__init__(steps=steps)                       # v6.3 모델 그대로 (노드 1,280개)
        self.flow = flow                                    # 'none' / 'fixed' / 'learn'
        r = self.pos.norm(dim=1)                            # 노드마다 중심에서의 거리 (0 ~ 0.95)
        speed = omega * (1 - r)                             # 도는 속도: 안쪽일수록 빠름, 겉면은 거의 0
        if flow == 'learn':                                 # 학습하는 흐름이면
            self.speed = nn.Parameter(speed.clone())        # 노드별 속도를 학습 (부호가 바뀌면 방향이 바뀜)
        else:
            self.register_buffer('speed', speed)            # 고정 흐름 (학습 안 함)

    def field_flow(self, center, log_r, rot, shrink, delta):
        # v6.3의 field와 같은 계산인데, 받는 노드 위치를 "보내는 노드 기준으로 상대적으로 돈 만큼" 돌려서 계산
        # delta[i, j] = (받는 노드 j가 돈 각도) - (보내는 노드 i가 돈 각도)
        #   → 보내는 노드 i가 자기 장을 들고 같이 돌았으니, i 입장에서는 j가 그 차이만큼만 움직인 것처럼 보임
        c, s = torch.cos(delta), torch.sin(delta)           # 회전용 cos, sin (n x n)
        px, py, pz = self.pos[:, 0], self.pos[:, 1], self.pos[:, 2]   # 받는 노드들의 원래 x, y, z
        x = px[None, :] * c - py[None, :] * s               # z축 기준으로 돌린 x (n x n)
        y = px[None, :] * s + py[None, :] * c               # 돌린 y
        z = pz[None, :].expand_as(x)                        # z는 그대로 (z축을 도니까)
        moved = torch.stack([x, y, z], dim=-1)              # 보내는 노드 입장에서 본 받는 노드 위치 (n x n x 3)
        diff = moved - center[:, None, :]                   # 받는 노드 위치 - 장 중심
        local = torch.einsum('ikl,ijk->ijl', rot, diff)     # 장의 회전 방향 기준 좌표로 (v6.3과 같음)
        r = torch.exp(log_r.clamp(math.log(0.03), math.log(1.5))) * shrink   # 축별 반경
        return torch.exp(-0.5 * (local / r[:, None, :]).pow(2).sum(-1))     # 타원체 가우시안 (n x n)

    def weight_flow(self, shrink, delta):
        # 흐름을 반영한 연결 세기 표 = 흥분 장 - 억제 장
        rot = M.quat_to_matrix(self.quat)                   # 장의 회전 방향
        w = torch.exp(self.a_exc)[:, None] * self.field_flow(self.c_exc, self.r_exc, rot, shrink, delta) \
          - torch.exp(self.a_inh)[:, None] * self.field_flow(self.c_inh, self.r_inh, rot, shrink, delta)
        return w * self.no_self                             # 자기 연결 제거

    def forward(self, x, record=False):
        b = x.shape[0]
        x = x.flatten(1)                                    # (이미지 수 x 784)
        gain = 2 * torch.sigmoid(self.gain_raw)             # 증폭률
        drive = x @ self.eye_weight()                       # 눈 덩어리 입력 (눈은 이미지 위에 있어서 흐름과 상관없음)
        brake = torch.exp(self.brake_raw)                   # 브레이크 세기
        keep = torch.sigmoid(self.recover_raw)              # 피로 유지 비율
        if self.flow == 'none':                             # 흐름 없음: 연결 세기를 한 번만 계산 (원래 v6.3과 같음)
            w_wide, w_narrow = self.weight(1.0), self.weight(0.5)
        s = torch.zeros(b, self.n, device=x.device)         # 노드 상태
        tired = torch.zeros(b, self.n, device=x.device)     # 피로도
        all_sum = torch.zeros(b, self.n, device=x.device)   # 걸음별 상태 합
        history = []
        for t in range(self.steps):
            if self.flow != 'none':                         # 흐름 있음: 걸음마다 노드가 돈 만큼 연결 세기를 새로 계산
                theta = self.speed * t                      # 노드마다 지금까지 돈 각도 (t걸음 x 속도)
                delta = theta[None, :] - theta[:, None]     # 받는 노드 각도 - 보내는 노드 각도 (n x n)
                w_wide = self.weight_flow(1.0, delta)       # 넓은 장
                w_narrow = self.weight_flow(0.5, delta)     # 좁은 장
            mix = tired / (1 + tired)                       # 피곤할수록 좁은 장
            spread = (s * (1 - mix)) @ w_wide + (s * mix) @ w_narrow   # 이웃에게서 받은 신호
            u = gain * spread + drive + self.bias - brake * tired      # 받은 신호 x 증폭 + 입력 + 기본값 - 피로 브레이크
            s = torch.tanh(F.relu(u))                       # 0~1 켜짐 정도
            tired = keep * tired + s                        # 피로도 갱신
            all_sum = all_sum + s                           # 걸음별 상태 모으기
            if record:
                history.append(s.detach())
        out = self.readout(all_sum / self.steps)            # 구 전체의 걸음 평균 상태에서 답
        return (out, history) if record else out


def neighbor_change(omega, steps, k=10):
    # 흐름 때문에 이웃이 얼마나 바뀌는지 미리 계산: 마지막 걸음에서 "가장 가까운 이웃 10개" 중 처음과 달라진 비율
    model = SphereFlow(steps=steps, flow='fixed', omega=omega)   # 고정 흐름 모델 하나 (위치와 속도만 씀)
    pos, theta = model.pos, model.speed * (steps - 1)       # 처음 위치, 마지막 걸음까지 돈 각도
    c, s = torch.cos(theta), torch.sin(theta)
    moved = torch.stack([pos[:, 0] * c - pos[:, 1] * s, pos[:, 0] * s + pos[:, 1] * c, pos[:, 2]], 1)   # 마지막 걸음 위치
    def knn(p):                                             # 노드마다 가장 가까운 k개의 번호
        d = torch.cdist(p, p) + torch.eye(len(p)) * 9       # 거리 (자기 자신은 아주 멀게)
        return d.topk(k, largest=False).indices
    a, b = knn(pos), knn(moved)                             # 처음 이웃, 마지막 이웃
    same = (a[:, :, None] == b[:, None, :]).any(-1).float().mean().item()   # 그대로인 이웃 비율
    return 1 - same                                         # 바뀐 비율


def main():
    notes_change = []                                       # 이웃 변화 정보
    for steps in STEPS_LIST:
        for name, om in [('약한', WEAK), ('강한', STRONG)]:
            notes_change.append(f'{steps}걸음 {name} 흐름: 마지막 걸음에 가까운 이웃 10개 중 {neighbor_change(om, steps) * 100:.0f}%가 바뀜')
    print('\n'.join(notes_change) + '\n')                   # 실험 전에 미리 보여 줌

    tables = []
    for ds in DATASETS:
        train, test = loaders(ds)                           # 데이터
        mlp = []
        compare(mlp, 'MLP h=61', lambda: M.small_mlp(61), train, test)   # 기준 MLP (걸음 수와 상관없어서 한 번만)
        for steps in STEPS_LIST:
            print(f'===== {ds} {steps}걸음 =====\n')
            res = list(mlp)                                 # 표 맨 위에 MLP
            compare(res, '흐름 없음 (원래 v6.3)', lambda s=steps: SphereFlow(s, 'none'), train, test)
            compare(res, '약한 고정 흐름', lambda s=steps: SphereFlow(s, 'fixed', WEAK), train, test)
            compare(res, '강한 고정 흐름', lambda s=steps: SphereFlow(s, 'fixed', STRONG), train, test)
            compare(res, '학습하는 흐름', lambda s=steps: SphereFlow(s, 'learn', WEAK), train, test)
            tables.append(table(f'{ds} {steps}걸음: 흐름 비교 (노드 1,280개)', res, 'MLP h=61',
                                ['판정 기준은 MLP. 흐름끼리는 "흐름 없음"과 평균, 범위를 직접 비교',
                                 '볼 점: 흐름이 있으면 12걸음에서도 덜 무너지는지',
                                 *[n for n in notes_change if n.startswith(f'{steps}걸음')]]))

    text = '\n\n'.join(tables)
    print('\n' + text)
    with open(SAVE_AS, 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print(f' → 이 표들을 {SAVE_AS} 파일에도 저장했어요.')


if __name__ == '__main__':
    main()
