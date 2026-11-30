# ============================================================
# 구형 장 네트워크 v6.6 = v6.5 + 흥분 노드 / 억제 노드 나누기 (데일의 원리)
#
# v6.5까지: 노드 하나가 흥분 장(+)과 억제 장(-)을 둘 다 펼침
# v6.6: 실제 뇌처럼 노드마다 한 종류만 보냄 (흥분성 세포 약 80%, 억제성 세포 약 20%)
#   - 흥분 노드: + 장 하나만 (이웃을 켜지게 밀어 줌)
#   - 억제 노드: - 장 하나만 (이웃을 꺼지게 누름, 흥분 장보다 1.6배 넓게 시작)
#   기대: 흥분이 커지면 억제 노드도 같이 켜져서 눌러 줌 → 걸음이 길어도 균형이 잡힘
#   덤: 노드마다 장이 하나라 파라미터가 약 9,000개 줄고, 연결 세기 계산도 절반
#
# 시작 세기 맞추기: 억제 노드가 적을수록 하나하나를 세게 시작해서,
#   구 전체의 흥분 총량과 억제 총량이 v6.5와 같아지게 함 (흥분 = 0.15/흥분 비율, 억제 = 0.04/억제 비율)
#
# 나머지는 v6.5와 같음: 줄무늬 눈 + 이전 상태 일부 유지 + 걸음별 가중치 + 즉시 학습(되감기 없음)
# inh_ratio=None이면 노드를 안 나눈 v6.5와 똑같은 모델
# replay.py에서 VERSION = 'v6_6', STEPS = 12로 바꾸면 3D 재생도 됨
#
# 실행: field_net_v6_5.py, field_net_v6_4.py, field_net_v6_3.py, test_v6_3_flow.py,
#       test_v6_3_nodes.py, test_v6_3_efficiency.py와 같은 폴더에서  python field_net_v6_6.py
#   → MNIST, Fashion-MNIST에서 기존 흥분/억제 방식 vs 분리 방식(8:2, 7:3, 5:5)만 12걸음으로 비교
# ============================================================

import math                          # 로그
import torch                         # PyTorch 본체
import field_net_v6_5 as P           # v6.5 (이걸 물려받음)

run = P.run                          # 학습 함수 (replay.py가 이 이름으로 씀)
small_mlp = P.small_mlp              # 비교용 MLP
N_SURF, N_MID = P.N_SURF, P.N_MID    # 영역 나누는 노드 수 (replay.py가 씀)
STEPS = 12                           # 기본 걸음 수 (즉시 학습이라 길어도 안 무너짐)


class SphereFieldNet(P.SphereFieldNet):

    def __init__(self, n_classes=10, steps=STEPS, inh_ratio=0.2, learn='instant', **kw):
        super().__init__(n_classes=n_classes, steps=steps, learn=learn, flow='none', **kw)   # v6.5 그대로 만들기
        self.inh_ratio = inh_ratio                           # 억제 노드 비율 (None이면 안 나눔 = v6.5)
        if inh_ratio is None:
            return                                           # 안 나누면 여기서 끝 (v6.5와 같음)
        n = self.n                                           # 노드 수 (1,280)
        g = torch.Generator().manual_seed(4321)              # 어느 노드가 억제 노드인지는 시드와 상관없이 항상 같게
        is_inh = torch.zeros(n, dtype=torch.bool)            # 억제 노드 표시 (처음엔 전부 흥분)
        is_inh[torch.randperm(n, generator=g)[:round(inh_ratio * n)]] = True   # 정해진 비율만큼 무작위로 억제 노드 지정
        with torch.no_grad():                                # 시작값을 직접 고치는 거라 기울기 계산 끔
            self.c_exc[is_inh] = self.c_inh[is_inh]          # 억제 노드의 장 중심 = 원래 억제 장 중심
            self.r_exc[is_inh] = math.log(0.25 * 1.6)        # 억제 노드의 장은 1.6배 넓게 시작
            self.a_exc[~is_inh] = math.log(0.15 / (1 - inh_ratio))   # 흥분 노드 세기: 흥분 총량이 v6.5와 같도록
            self.a_exc[is_inh] = math.log(0.04 / inh_ratio)          # 억제 노드 세기: 억제 총량이 v6.5와 같도록
        self.register_buffer('sign', torch.where(is_inh, -1.0, 1.0))   # 흥분 노드 +1, 억제 노드 -1 (학습 안 함)
        self.register_buffer('is_inh', is_inh)               # 어느 노드가 억제 노드인지 (3D 재생 등에서 볼 수 있게 저장)
        del self.c_inh, self.r_inh, self.a_inh               # 이제 안 쓰는 두 번째 장은 지움 (파라미터 수도 정확해짐)

    def weight(self, shrink=1.0):
        if self.inh_ratio is None:                           # 안 나눴으면 v6.5와 같은 계산 (흥분 장 - 억제 장)
            return super().weight(shrink)
        # 나눴으면: 노드 i → 노드 j 연결 세기 = (흥분 노드 +, 억제 노드 -) x 세기 x 장이 j에 닿는 정도
        rot = P.V.M.quat_to_matrix(self.quat)                # 장의 회전 방향
        f = self.field(self.c_exc, self.r_exc, rot, shrink)  # 노드마다 장 하나 (n x n) → 계산 절반
        w = (self.sign * torch.exp(self.a_exc))[:, None] * f # 부호 x 세기 x 닿는 정도
        return w * self.no_self                              # 자기 연결 제거


# ============================================================
# 실행: 흥분/억제 방식만 비교 (12걸음, 즉시 학습)
# ============================================================
if __name__ == '__main__':
    from test_v6_3_efficiency import compare, table, loaders   # 시드 반복 실행, 정리 표, 데이터 불러오기

    # --- 실험 설정: 흥분/억제 방식만 비교 (다른 조건은 전부 같음) ---
    DATASETS = ['MNIST', 'FashionMNIST']                     # 하나만 보려면 하나만 남기기
    RATIOS = [0.2, 0.3, 0.5]                                 # 억제 노드 비율 (0.2 = 흥분 8 : 억제 2)
    BASE = '기존: 노드마다 흥분+억제'                          # 비교 기준이 되는 기존 방식 이름

    tables = []
    for ds in DATASETS:
        print(f'===== {ds} =====\n')
        train, test = loaders(ds)
        res = []
        compare(res, BASE, lambda: SphereFieldNet(inh_ratio=None), train, test)   # 기존 방식 (= v6.5와 같은 구조)
        for p in RATIOS:                                     # 분리 방식, 억제 노드 비율별로
            label = f'분리: 흥분:억제 = {round((1 - p) * 10)}:{round(p * 10)}'
            compare(res, label, lambda p=p: SphereFieldNet(inh_ratio=p), train, test)
        tables.append(table(f'{ds}: 흥분/억제 방식 비교 (노드 1,280개, 12걸음, 즉시 학습)', res, BASE,
                            ['기준 = 기존 방식 (노드 하나가 흥분 장과 억제 장을 둘 다 가짐). 나머지 조건은 전부 같음',
                             '분리 방식은 노드당 장이 하나라 파라미터가 약 9,000개 적음',
                             '볼 점: 파라미터가 적은데도 기존과 비슷하거나 나은지, 어떤 비율이 가장 좋은지',
                             '참고 (지난 실험): MLP h=61은 MNIST 0.9683, Fashion 0.8601']))
    text = '\n\n'.join(tables)
    print('\n' + text)
    with open('result_v6_6.txt', 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print(' → 이 표들을 result_v6_6.txt 파일에도 저장했어요.')
