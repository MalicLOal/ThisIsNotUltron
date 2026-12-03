# ============================================================
# 흥분 노드 / 억제 노드 나누기 실험 (데일의 원리)
#
# 생각: 지금은 노드 하나가 흥분 장(+)과 억제 장(-)을 둘 다 펼침
#       실제 뇌는 세포마다 한 종류만 보냄: 흥분성 세포 약 80%, 억제성 세포 약 20% ("데일의 원리")
#       → 노드를 아예 두 종류로 나누면?
#         - 흥분 노드: + 장 하나만 펼침 (이웃을 켜지게 밀어 줌)
#         - 억제 노드: - 장 하나만 펼침 (이웃을 꺼지게 누름, 처음엔 흥분 장보다 1.6배 넓게)
#       기대: 흥분이 커지면 억제 노드도 같이 켜져서 눌러 줌 → 걸음이 길어도 폭주하거나 다 같이 닮아 가는 걸 막아 줄지도
#       덤: 노드마다 장이 하나라서 파라미터가 줄고(노드당 7개), 연결 세기 계산도 절반으로 줄어 빨라짐
#
# 시작 세기 맞추기: 억제 노드가 적을수록 하나하나를 세게 시작해서,
#   구 전체의 흥분 총량과 억제 총량이 원래 v6.4와 같아지게 함
#   (흥분 세기 = 0.15 / 흥분 비율, 억제 세기 = 0.04 / 억제 비율)
#
# 비교하는 모델 (v6.4 기반: 이전 상태 유지 + 걸음별 가중치 + 줄무늬 눈, 흐름 없음)
#   MLP h=61 / v6.4 (원래: 노드마다 흥분+억제) / 흥분:억제 = 8:2 / 7:3 / 5:5
#   걸음 수: 4걸음, 12걸음  /  데이터: MNIST, Fashion-MNIST
#
# 실행: field_net_v6_4.py, field_net_v6_3.py, test_v6_3_flow.py, test_v6_3_nodes.py, test_v6_3_efficiency.py와
#       같은 폴더에서  python test_v6_4_dale.py
# 오래 걸리면 test_v6_3_efficiency.py의 SEEDS를 [0]으로, 아래 DATASETS를 하나로 줄이기
# ============================================================

import math                          # 로그
import torch                         # PyTorch 본체
import field_net_v6_4 as V           # v6.4 (이걸 물려받아서 노드 종류만 나눔)
from test_v6_3_efficiency import compare, table, loaders   # 시드 반복 실행, 정리 표, 데이터 불러오기

STEPS_LIST = [4, 12]                 # 걸음 수
DATASETS = ['MNIST', 'FashionMNIST'] # 데이터
RATIOS = [0.2, 0.3, 0.5]             # 억제 노드 비율 (0.2 = 흥분 8 : 억제 2)
SAVE_AS = 'result_dale_v6_4.txt'     # 마지막 정리 표 저장 파일


class SphereDale(V.SphereFieldNet):
    # v6.4를 물려받고, 노드마다 흥분 장 또는 억제 장 하나만 갖게 바꿈

    def __init__(self, steps, inh_ratio):
        super().__init__(steps=steps, flow='none')          # v6.4 그대로 만들기 (흐름은 끔)
        n = self.n                                          # 노드 수 (1,280)
        g = torch.Generator().manual_seed(4321)             # 어느 노드가 억제 노드인지는 시드와 상관없이 항상 같게
        is_inh = torch.zeros(n, dtype=torch.bool)           # 억제 노드 표시 (처음엔 전부 흥분)
        is_inh[torch.randperm(n, generator=g)[:round(inh_ratio * n)]] = True   # 정해진 비율만큼 무작위로 억제 노드 지정
        with torch.no_grad():                               # 시작값을 직접 고치는 거라 기울기 계산 끔
            # 장 하나짜리로 합치기: 흥분 노드는 원래 흥분 장을, 억제 노드는 원래 억제 장의 시작값을 씀
            self.c_exc[is_inh] = self.c_inh[is_inh]         # 억제 노드의 장 중심 = 원래 억제 장 중심
            self.r_exc[is_inh] = math.log(0.25 * 1.6)       # 억제 노드의 장은 1.6배 넓게 시작
            self.a_exc[~is_inh] = math.log(0.15 / (1 - inh_ratio))   # 흥분 노드 세기: 흥분 총량이 원래와 같도록
            self.a_exc[is_inh] = math.log(0.04 / inh_ratio)          # 억제 노드 세기: 억제 총량이 원래와 같도록
        self.register_buffer('sign', torch.where(is_inh, -1.0, 1.0))   # 흥분 노드 +1, 억제 노드 -1 (학습 안 함)
        del self.c_inh, self.r_inh, self.a_inh              # 이제 안 쓰는 두 번째 장은 지움 (파라미터 수도 정확해짐)
        self.inh_ratio = inh_ratio

    def weight(self, shrink=1.0):
        # 노드 i → 노드 j 연결 세기 = (흥분 노드면 +, 억제 노드면 -) x 세기 x 장이 j에 닿는 정도
        rot = V.M.quat_to_matrix(self.quat)                 # 장의 회전 방향
        f = self.field(self.c_exc, self.r_exc, rot, shrink) # 노드마다 장 하나 (n x n) → 원래보다 계산 절반
        w = (self.sign * torch.exp(self.a_exc))[:, None] * f   # 부호 x 세기 x 닿는 정도
        return w * self.no_self                             # 자기 연결 제거


def main():
    tables = []
    for ds in DATASETS:
        train, test = loaders(ds)                           # 데이터
        mlp = []
        compare(mlp, 'MLP h=61', lambda: V.small_mlp(61), train, test)   # 기준 MLP (걸음 수와 상관없어서 한 번만)
        for steps in STEPS_LIST:
            print(f'===== {ds} {steps}걸음 =====\n')
            res = list(mlp)                                 # 표 맨 위에 MLP
            compare(res, 'v6.4 (노드마다 흥분+억제)', lambda s=steps: V.SphereFieldNet(steps=s, flow='none'), train, test)
            for p in RATIOS:                                # 억제 비율별로
                label = f'흥분:억제 = {round((1 - p) * 10)}:{round(p * 10)}'
                compare(res, label, lambda s=steps, p=p: SphereDale(s, p), train, test)
            ref = {('MNIST', 4): 'v6.4 4걸음 0.9762', ('MNIST', 12): 'v6.4 12걸음 0.9700, v6.3 12걸음 0.9588',
                   ('FashionMNIST', 4): 'v6.4 4걸음 0.8593', ('FashionMNIST', 12): 'v6.4 12걸음 0.8314'}[(ds, steps)]
            tables.append(table(f'{ds} {steps}걸음: 흥분/억제 노드 나누기 (노드 1,280개)', res, 'MLP h=61',
                                ['판정 기준은 MLP. 노드 종류를 나눈 모델끼리는 "v6.4" 줄과 평균, 범위를 직접 비교',
                                 '나눈 모델은 노드당 장이 하나라 파라미터가 v6.4보다 약 9,000개 적음',
                                 '볼 점: 12걸음에서 덜 무너지는지 (특히 Fashion), 어떤 비율이 가장 좋은지',
                                 f'참고 (지난 실험): {ref}']))
    text = '\n\n'.join(tables)
    print('\n' + text)
    with open(SAVE_AS, 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print(f' → 이 표들을 {SAVE_AS} 파일에도 저장했어요.')


if __name__ == '__main__':
    main()
