# ============================================================
# 장(Field) 연결 신경망 v2 - 주석 버전
#
# v1에서 바뀐 점 (v1 정확도가 92% 근처에서 막힌 원인을 고치려는 것)
#   1. 반경을 차원마다 따로 둔다
#      → 장이 동그란 공이 아니라 타원 모양. 노드마다 "신경 쓰는 차원"이 달라짐
#   2. 받는 노드도 자기 장(위치 + 차원별 반경)과 세기를 갖는다
#      → 보내는 쪽만 개성이 있던 v1과 달리, 받는 쪽도 개성이 생김
#   3. 연결 강도 = 두 장이 겹치는 정도 (가우시안 두 개의 겹침 적분)
#      → 적분 결과가 깔끔한 공식으로 나와서 실제로 적분을 돌릴 필요가 없음
#   4. 반경 점점 좁히기 (빅뱅 아이디어를 안정적으로 바꾼 것)
#      → 처음엔 장을 넓게 시작해서 모두 연결된 상태로 학습하다가, 점점 좁혀서 골라 연결
# ============================================================

# --- 필요한 도구(라이브러리) 불러오기 ---
import math                          # 로그(log) 같은 수학 함수
import torch                         # PyTorch 본체: 행렬 계산 + 자동 미분(역전파)
import torch.nn as nn                # 신경망 부품들
import torch.nn.functional as F      # 손실 함수 같은 계산 함수들
from torchvision import datasets, transforms   # MNIST 데이터셋과 이미지 변환 도구


# ============================================================
# 1. 장 연결 층 v2
# ============================================================
class FieldLayerV2(nn.Module):                   # PyTorch 신경망 부품으로 선언

    def __init__(self, n_in, n_out, dim=16):     # n_in=보내는 노드 수, n_out=받는 노드 수, dim=공간 차원 수
        super().__init__()                       # PyTorch 부품 초기화 관용구

        # 초기 반경 크기: 무작위로 뿌린 노드 사이 거리와 비슷한 크기로 맞춤
        # (너무 작으면 연결이 다 0, 너무 크면 연결이 다 똑같아짐)
        init_log_s = 0.5 * math.log(dim / 3)     # 반경은 음수가 되면 안 되니까 log로 저장

        # --- 보내는 노드들 ---
        self.p_in  = nn.Parameter(torch.randn(n_in, dim))               # 위치: (n_in × dim)
        self.s_in  = nn.Parameter(torch.full((n_in, dim), init_log_s))  # 차원별 반경(log): (n_in × dim)  ← v2 새로 추가: 차원마다 따로
        self.a_in  = nn.Parameter(torch.randn(n_in) * 2 / math.sqrt(n_in))  # 세기(+흥분 / -억제)

        # --- 받는 노드들 ---
        self.p_out = nn.Parameter(torch.randn(n_out, dim))              # 위치: (n_out × dim)
        self.s_out = nn.Parameter(torch.full((n_out, dim), init_log_s)) # 차원별 반경(log)  ← v2 새로 추가: 받는 쪽도 장을 가짐
        self.a_out = nn.Parameter(1 + 0.1 * torch.randn(n_out))         # 받는 쪽 세기  ← v2 새로 추가. 1 근처에서 시작
        self.bias  = nn.Parameter(torch.zeros(n_out))                   # 받는 노드마다 기본값(편향)

        self.spread = 1.0                        # 반경 배율. 학습 초반엔 크게, 점점 1로 줄임 (학습되는 값 아님, 바깥에서 조절)

    def weight(self):                            # 노드 정보로부터 연결 강도 표(n_in × n_out)를 계산
        var_in  = torch.exp(2 * self.s_in)       # 보내는 쪽 차원별 반경을 제곱(분산)으로: (n_in × dim)
        var_out = torch.exp(2 * self.s_out)      # 받는 쪽 차원별 반경 제곱: (n_out × dim)

        # 모든 (보내는 노드 i, 받는 노드 j, 차원 k) 조합을 한꺼번에 계산하기 위해 모양을 맞춤
        # [:, None, :]는 가운데에 빈 칸을 하나 끼워 넣어 (n_in × 1 × dim) 모양으로 만드는 것
        diff2 = (self.p_in[:, None, :] - self.p_out[None, :, :]).pow(2)  # 차원별 거리 제곱: (n_in × n_out × dim)
        var   = (var_in[:, None, :] + var_out[None, :, :]) * self.spread # 두 장의 반경 제곱을 더함 (겹침 적분 공식): (n_in × n_out × dim)

        # 겹침 정도: 차원마다 (거리² / 반경²)를 더해서 지수함수에 넣음
        # 반경이 넓은 차원은 거리가 멀어도 값이 작게 더해짐 = 사실상 그 차원은 무시
        overlap = torch.exp(-(diff2 / (2 * var)).sum(-1))                # (n_in × n_out), 0~1 사이 값

        return self.a_in[:, None] * overlap * self.a_out[None, :]        # 보내는 세기 × 겹침 × 받는 세기

    def forward(self, x):                        # 데이터가 이 층을 통과할 때
        return x @ self.weight() + self.bias     # 행렬곱 + 편향 (일반 층과 똑같은 모양의 계산)


# ============================================================
# 2. 모델 만들기
# ============================================================
class FieldModelV2(nn.Module):                   # 장 연결 층 두 개로 만든 모델
    def __init__(self, dim):
        super().__init__()
        self.l1 = FieldLayerV2(784, 256, dim)    # 784(픽셀) → 256(은닉 노드)
        self.l2 = FieldLayerV2(256, 10, dim)     # 256 → 10(숫자 0~9 점수)

    def set_spread(self, s):                     # 두 층의 반경 배율을 한꺼번에 바꾸는 함수
        self.l1.spread = s
        self.l2.spread = s

    def forward(self, x):
        x = x.flatten(1)                         # 28×28 이미지를 784칸 한 줄로 펼침
        x = F.relu(self.l1(x))                   # 1층 통과 후 ReLU(음수는 0)
        return self.l2(x)                        # 2층 통과 → 10개 점수

def mlp_model():                                 # 비교용 일반 신경망 (v1 때와 같음)
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))


# ============================================================
# 3. 학습하고 평가하는 함수
# ============================================================
def run(model, train, test, epochs=5, lr=3e-3, spread_start=3.0):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'   # GPU 있으면 GPU, 없으면 CPU
    model.to(dev)                                # 모델을 그 장치로 옮김
    opt = torch.optim.Adam(model.parameters(), lr=lr)      # 최적화기 (경사하강법 개선판)
    total_steps = epochs * len(train)            # 전체 학습 걸음 수
    step = 0                                     # 지금까지 걸은 걸음 수

    for ep in range(epochs):                     # 정해진 바퀴 수만큼 반복
        model.train()                            # 학습 모드
        for x, y in train:                       # 128장씩 꺼냄
            # 반경 점점 좁히기: 학습 진행률(0→1)에 따라 배율을 spread_start에서 1로 줄임
            if hasattr(model, 'set_spread'):     # 장 연결 모델일 때만 (일반 MLP엔 없음)
                progress = step / total_steps                     # 0에서 1로 증가
                model.set_spread(spread_start ** (1 - progress)) # 3 → 1로 부드럽게 감소
            x, y = x.to(dev), y.to(dev)          # 데이터를 같은 장치로
            loss = F.cross_entropy(model(x), y)  # 순전파 + 오차 계산
            opt.zero_grad()                      # 지난번 기울기 지우기
            loss.backward()                      # 역전파: 위치, 반경, 세기의 기울기 계산
            opt.step()                           # 경사하강: 조금씩 고치기
            step += 1                            # 걸음 수 하나 증가
        print(f'  epoch {ep + 1}/{epochs} done, last loss {loss.item():.3f}')

    model.eval()                                 # 평가 모드
    correct = 0                                  # 맞힌 개수
    with torch.no_grad():                        # 평가할 땐 기울기 계산 끔
        for x, y in test:
            pred = model(x.to(dev)).argmax(1)    # 가장 점수 높은 숫자를 고름
            correct += (pred.cpu() == y).sum().item()   # 맞힌 개수 더하기
    params = sum(p.numel() for p in model.parameters())   # 파라미터 개수
    return params, correct / len(test.dataset)   # (파라미터 수, 정확도)


# ============================================================
# 4. 실행 부분
# ============================================================
if __name__ == '__main__':
    tf = transforms.ToTensor()                   # 이미지를 숫자 텐서로 바꾸는 변환
    train = torch.utils.data.DataLoader(         # 학습용 6만 장, 128장씩 섞어서
        datasets.MNIST('data', True, tf, download=True), batch_size=128, shuffle=True)
    test  = torch.utils.data.DataLoader(         # 시험용 1만 장, 1000장씩
        datasets.MNIST('data', False, tf, download=True), batch_size=1000)

    print('MLP 학습 중...')
    print('MLP          (파라미터 수, 정확도) =', run(mlp_model(), train, test))

    for d in [4, 16, 64]:                        # 공간 차원 수를 바꿔 가며 비교
        print(f'Field v2 d={d} 학습 중...')
        print(f'Field v2 d={d} (파라미터 수, 정확도) =', run(FieldModelV2(d), train, test))
