# ============================================================
# 장(Field) 연결 신경망 v3 - 주석 버전
#
# v2의 문제: 연결 부호(+/-)가 "보내는 세기 부호 x 받는 세기 부호"로만 정해져서
#            은닉 뉴런마다 자기만의 부호 패턴(여기는 +, 저기는 -)을 못 가짐
#
# v3의 해결: 보내는 노드마다 장을 두 겹으로 준다 (망막 세포의 "중심-주변" 구조)
#   - 흥분 장: 범위 안의 받는 노드에 + 영향
#   - 억제 장: 위치와 반경이 따로 있고, 범위 안의 받는 노드에 - 영향
#   - 연결 강도 = (흥분 장 겹침) - (억제 장 겹침)
#   → 부호가 "위치"로 정해짐. 흥분 장에 가까운 노드는 +, 억제 장에 가까운 노드는 -
#
# 실험: 파라미터 수를 맞춘 작은 MLP와 시드 3개씩 비교
#   장 d=4 (약 2만 1천 개)  vs  MLP h=27 (약 2만 1천 개)
#   장 d=8 (약 4만 개)      vs  MLP h=50 (약 4만 개)
# ============================================================

import math                          # 로그(log), 제곱근 같은 수학 함수
import torch                         # PyTorch 본체: 행렬 계산 + 자동 미분(역전파)
import torch.nn as nn                # 신경망 부품들
import torch.nn.functional as F      # 손실 함수 같은 계산 함수들
from torchvision import datasets, transforms   # MNIST 데이터셋과 이미지 변환 도구


# ============================================================
# 1. 두 장의 겹침 정도를 계산하는 함수 (v2의 겹침 적분 공식을 따로 뺀 것)
# ============================================================
def overlap(p_a, log_s_a, p_b, log_s_b, spread):
    # p_a: 보내는 쪽 위치 (n_in x dim), log_s_a: 보내는 쪽 차원별 반경(log)
    # p_b: 받는 쪽 위치 (n_out x dim), log_s_b: 받는 쪽 차원별 반경(log)
    var_a = torch.exp(2 * log_s_a)                                   # 반경 제곱 (n_in x dim)
    var_b = torch.exp(2 * log_s_b)                                   # 반경 제곱 (n_out x dim)
    diff2 = (p_a[:, None, :] - p_b[None, :, :]).pow(2)               # 차원별 거리 제곱 (n_in x n_out x dim)
    var   = (var_a[:, None, :] + var_b[None, :, :]) * spread         # 두 반경 제곱의 합 x 반경 배율
    return torch.exp(-(diff2 / (2 * var)).sum(-1))                   # 겹침 정도 (n_in x n_out), 0~1


# ============================================================
# 2. 장 연결 층 v3
# ============================================================
class FieldLayerV3(nn.Module):                   # PyTorch 신경망 부품으로 선언

    def __init__(self, n_in, n_out, dim=4):      # n_in=보내는 노드 수, n_out=받는 노드 수, dim=공간 차원 수
        super().__init__()                       # PyTorch 부품 초기화 관용구
        init_log_s = 0.5 * math.log(dim / 3)     # 초기 반경(log): 노드 사이 거리와 비슷한 크기
        amp = 8 / math.sqrt(n_in)                # 초기 세기 크기: 신호가 층을 지나며 너무 작아지지 않게

        # --- 보내는 노드: 흥분 장 ---
        self.p_exc = nn.Parameter(torch.randn(n_in, dim))                   # 흥분 장 위치
        self.s_exc = nn.Parameter(torch.full((n_in, dim), init_log_s))      # 흥분 장 차원별 반경(log)
        self.a_exc = nn.Parameter(torch.full((n_in,), math.log(amp)))       # 흥분 세기(log로 저장 → 항상 양수)

        # --- 보내는 노드: 억제 장 (v3 새로 추가) ---
        # 흥분 장 근처에서, 조금 더 넓게, 조금 더 약하게 시작 → 가운데는 +, 둘레는 - (중심-주변)
        self.p_inh = nn.Parameter(self.p_exc.detach() + 0.5 * torch.randn(n_in, dim))   # 억제 장 위치 (흥분 장 근처)
        self.s_inh = nn.Parameter(torch.full((n_in, dim), init_log_s + math.log(1.5)))  # 억제 장 반경 (1.5배 넓게)
        self.a_inh = nn.Parameter(torch.full((n_in,), math.log(0.8 * amp)))             # 억제 세기 (0.8배 약하게)

        # --- 받는 노드 ---
        self.p_out = nn.Parameter(torch.randn(n_out, dim))                  # 위치
        self.s_out = nn.Parameter(torch.full((n_out, dim), init_log_s))     # 차원별 반경(log)
        self.g_out = nn.Parameter(torch.zeros(n_out))                       # 받는 쪽 증폭(log, 0 → 1배). 양수로 고정해서 부호는 위치가 정하게
        self.bias  = nn.Parameter(torch.zeros(n_out))                       # 편향

        self.spread = 1.0                        # 반경 배율 (학습 초반 크게, 점점 1로. 학습되는 값 아님)

    def weight(self):                            # 노드 정보로 연결 강도 표 (n_in x n_out) 계산
        ov_exc = overlap(self.p_exc, self.s_exc, self.p_out, self.s_out, self.spread)  # 흥분 장 겹침
        ov_inh = overlap(self.p_inh, self.s_inh, self.p_out, self.s_out, self.spread)  # 억제 장 겹침
        w = torch.exp(self.a_exc)[:, None] * ov_exc - torch.exp(self.a_inh)[:, None] * ov_inh  # 흥분 - 억제
        return w * torch.exp(self.g_out)[None, :]                         # 받는 쪽 증폭 곱하기

    def forward(self, x):                        # 데이터가 이 층을 통과할 때
        return x @ self.weight() + self.bias     # 행렬곱 + 편향


# ============================================================
# 3. 모델 만들기
# ============================================================
class FieldModelV3(nn.Module):                   # 장 연결 층 v3 두 개로 만든 모델
    def __init__(self, dim):
        super().__init__()
        self.l1 = FieldLayerV3(784, 256, dim)    # 784(픽셀) → 256(은닉 노드)
        self.l2 = FieldLayerV3(256, 10, dim)     # 256 → 10(숫자 0~9 점수)

    def set_spread(self, s):                     # 두 층의 반경 배율을 한꺼번에 바꿈
        self.l1.spread = s
        self.l2.spread = s

    def forward(self, x):
        x = x.flatten(1)                         # 28x28 이미지를 784칸으로 펼침
        x = F.relu(self.l1(x))                   # 1층 + ReLU
        return self.l2(x)                        # 2층 → 10개 점수

def small_mlp(h):                                # 비교용 작은 MLP. h = 은닉 뉴런 수
    return nn.Sequential(nn.Flatten(), nn.Linear(784, h), nn.ReLU(), nn.Linear(h, 10))


# ============================================================
# 4. 학습하고 평가하는 함수 (v2와 같음, 출력만 짧게)
# ============================================================
def run(model, train, test, epochs=5, lr=3e-3, spread_start=3.0):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'   # GPU 있으면 GPU
    model.to(dev)                                # 모델을 그 장치로
    opt = torch.optim.Adam(model.parameters(), lr=lr)      # 최적화기
    total_steps = epochs * len(train)            # 전체 학습 걸음 수
    step = 0                                     # 지금까지 걸음 수
    for ep in range(epochs):
        model.train()                            # 학습 모드
        for x, y in train:                       # 128장씩
            if hasattr(model, 'set_spread'):     # 장 모델일 때만 반경 배율 조절
                model.set_spread(spread_start ** (1 - step / total_steps))   # 3 → 1로 점점
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x), y)  # 순전파 + 오차
            opt.zero_grad()                      # 지난 기울기 지우기
            loss.backward()                      # 역전파
            opt.step()                           # 경사하강
            step += 1
    model.eval()                                 # 평가 모드
    correct = 0
    with torch.no_grad():
        for x, y in test:
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()  # 맞힌 개수
    params = sum(p.numel() for p in model.parameters())   # 파라미터 수
    return params, correct / len(test.dataset)   # (파라미터 수, 정확도)


def compare(name, make_model, train, test, seeds=(0, 1, 2)):
    # 같은 모델을 시드만 바꿔 여러 번 학습하고, 정확도 평균과 범위를 출력
    accs = []                                    # 시드별 정확도를 모을 목록
    for seed in seeds:
        torch.manual_seed(seed)                  # 무작위 출발점 고정
        params, acc = run(make_model(), train, test)
        accs.append(acc)
        print(f'  {name} seed={seed}: {acc:.4f}')
    mean = sum(accs) / len(accs)                 # 평균
    print(f'{name} | 파라미터 {params} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f}\n')


# ============================================================
# 5. 실행 부분
# ============================================================
if __name__ == '__main__':
    tf = transforms.ToTensor()                   # 이미지를 숫자 텐서로
    train = torch.utils.data.DataLoader(datasets.MNIST('data', True, tf, download=True), batch_size=128, shuffle=True)
    test  = torch.utils.data.DataLoader(datasets.MNIST('data', False, tf, download=True), batch_size=1000)

    # 파라미터 수를 맞춘 쌍끼리 비교 (작은 MLP 먼저, 금방 끝남)
    compare('MLP h=27   ', lambda: small_mlp(27),     train, test)   # 약 2만 1천 개
    compare('Field v3 d=4', lambda: FieldModelV3(4),  train, test)   # 약 2만 1천 개
    compare('MLP h=50   ', lambda: small_mlp(50),     train, test)   # 약 4만 개
    compare('Field v3 d=8', lambda: FieldModelV3(8),  train, test)   # 약 4만 개
