# ============================================================
# 구형 장 네트워크 v6.5 = v6.4 + 즉시 학습
#
# 배경: 학습 방법 비교 실험에서, 12걸음이 무너지는 원인이 "역전파가 긴 걸음을 끝까지 되감는 것"으로 확정됨
#       (12걸음: 역전파 0.9562 → 되감기 없는 즉시 학습 0.9758, 6걸음 어떤 방법보다도 높았음)
#
# v6.4에서 바뀐 점: 학습 방법 하나
#   즉시 학습: 매 걸음마다 과거와의 연결을 끊어서(detach), 역전파가 과거로 되감지 않게 함
#     → 각 걸음은 "이번 걸음의 내 상태가 답에 얼마나 도움 됐나"만 보고 배움
#     → 걸음 사이의 연결(장)도 "바로 전 걸음 상태 → 이번 걸음 상태" 한 칸 안에서는 그대로 배움
#   계산(답을 내는 과정)은 v6.4와 완전히 같음. 배우는 방법만 다름
#   (learn='bptt'로 하면 v6.4와 똑같이 끝까지 되감는 역전파)
#
# replay.py에서 VERSION = 'v6_5'로 바꾸면 3D 재생도 그대로 됨
#
# 실행: field_net_v6_4.py, field_net_v6_3.py, test_v6_3_flow.py, test_v6_3_nodes.py, test_v6_3_efficiency.py와
#       같은 폴더에서  python field_net_v6_5.py
#   → MNIST, Fashion-MNIST에서 MLP / v6.4(역전파, 4걸음) / v6.5 4·12·24걸음을 비교하고 마지막에 표로 정리
# ============================================================

import torch                         # PyTorch 본체
import torch.nn.functional as F      # relu, softmax 등
import field_net_v6_4 as V           # v6.4 (이걸 물려받음)

run = V.run                          # 학습 함수 (v6.3과 같음, replay.py가 이 이름으로 씀)
small_mlp = V.small_mlp              # 비교용 MLP
N_SURF, N_MID = V.N_SURF, V.N_MID    # 영역 나누는 노드 수 (replay.py가 씀)


class SphereFieldNet(V.SphereFieldNet):

    def __init__(self, n_classes=10, steps=12, learn='instant', **kw):
        super().__init__(n_classes=n_classes, steps=steps, **kw)   # v6.4 그대로 (줄무늬 눈, 이전 상태 유지, 걸음별 가중치)
        self.learn = learn                                   # 'instant'(즉시 학습) 또는 'bptt'(끝까지 되감는 역전파)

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
            if self.learn == 'instant':                      # v6.5: 즉시 학습
                s, tired = s.detach(), tired.detach()        #   지난 걸음 상태는 계산에만 쓰고, 역전파가 그걸 타고 과거로 가지 못하게 끊음
            if self.flow != 'none':                          # 흐름이 있으면 걸음마다 노드가 돈 만큼 새로 계산
                theta = self.speed * t
                delta = theta[None, :] - theta[:, None]
                w_wide, w_narrow = self.weight_flow(1.0, delta), self.weight_flow(0.5, delta)
            mix = tired / (1 + tired)                        # 피곤할수록 좁은 장
            spread = (s * (1 - mix)) @ w_wide + (s * mix) @ w_narrow   # 이웃에게서 받은 신호
            u = gain * spread + drive + self.bias - brake * tired      # 받은 신호 x 증폭 + 입력 + 기본값 - 피로 브레이크
            fire = torch.tanh(F.relu(u))                     # 이번 걸음에 새로 켜지는 정도 (0~1)
            s = hold * s + (1 - hold) * fire if self.leak else fire   # 이전 상태를 일부 남기고 섞음
            tired = keep * tired + fire                      # 피로는 새로 켜진 만큼 쌓임
            states.append(s)
        stack = torch.stack(states)                          # (걸음 x 이미지 수 x 노드 수)
        if self.step_weights:                                # 걸음별 가중치로 섞어서 읽기
            w = torch.softmax(self.step_w, 0)
            avg = (w[:, None, None] * stack).sum(0)
        else:
            avg = stack.mean(0)
        out = self.readout(avg)                              # 구 전체 상태에서 답
        return (out, [s.detach() for s in states]) if record else out


# ============================================================
# 실행: v6.5 비교 실험
# ============================================================
if __name__ == '__main__':
    from test_v6_3_efficiency import compare, table, loaders   # 시드 반복 실행, 정리 표, 데이터 불러오기

    tables = []
    for ds in ['MNIST', 'FashionMNIST']:                     # 숫자, 옷 사진 둘 다
        print(f'===== {ds} =====\n')
        train, test = loaders(ds)
        res = []
        compare(res, 'MLP h=61', lambda: small_mlp(61), train, test)
        compare(res, 'v6.4 역전파 (4걸음)', lambda: SphereFieldNet(steps=4, learn='bptt'), train, test)
        compare(res, 'v6.5 즉시 학습 (4걸음)', lambda: SphereFieldNet(steps=4), train, test)
        compare(res, 'v6.5 즉시 학습 (12걸음)', lambda: SphereFieldNet(steps=12), train, test)
        compare(res, 'v6.5 즉시 학습 (24걸음)', lambda: SphereFieldNet(steps=24), train, test)
        ref = ('참고 (지난 실험): v6.4 역전파 12걸음 0.9700, v6.3 즉시 학습 12걸음 0.9758' if ds == 'MNIST'
               else '참고 (지난 실험): v6.4 역전파 12걸음 0.8314 (크게 무너졌던 곳)')
        tables.append(table(f'{ds}: v6.5 비교 (노드 1,280개)', res, 'MLP h=61',
                            ['v6.5 = v6.4 + 즉시 학습 (매 걸음 되감기를 끊음). 계산은 v6.4와 같고 배우는 방법만 다름',
                             '파라미터 수는 v6.4와 같음 (약 52,500개, MLP h=61보다 약 8% 큼)',
                             '볼 점: Fashion 12걸음이 살아나는지, 걸음을 24까지 늘려도 계속 버티거나 좋아지는지',
                             ref]))
    text = '\n\n'.join(tables)
    print('\n' + text)
    with open('result_v6_5.txt', 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print(' → 이 표들을 result_v6_5.txt 파일에도 저장했어요.')
