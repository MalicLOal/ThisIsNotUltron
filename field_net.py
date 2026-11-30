# ============================================================
# 장(Field) 연결 신경망 v1 - 주석 버전
# 간선마다 가중치를 저장하지 않고, 노드마다 "위치 + 반경 + 세기"만 저장해서
# 연결 강도를 거리로 계산하는 실험 코드
# ============================================================

# --- 필요한 도구(라이브러리) 불러오기 ---
import math                          # 로그(log) 같은 수학 함수를 쓰기 위해
import torch                         # PyTorch 본체: 행렬 계산 + 자동 미분(역전파)
import torch.nn as nn                # 신경망 부품(층, 파라미터 등)을 nn이라는 짧은 이름으로
import torch.nn.functional as F      # 손실 함수 같은 계산 함수들을 F라는 짧은 이름으로
from torchvision import datasets, transforms   # MNIST 데이터셋과 이미지 변환 도구


# ============================================================
# 1. 장 연결 층 (이번 실험의 핵심)
#    일반 층은 (입력 수 × 출력 수)개의 가중치를 전부 저장하지만,
#    이 층은 노드마다 위치/반경/세기만 저장하고 가중치를 그때그때 계산한다.
# ============================================================
class FieldLayer(nn.Module):                     # nn.Module을 상속 = "PyTorch 신경망 부품"으로 만든다는 뜻

    def __init__(self, n_in, n_out, dim=16):     # 부품을 처음 만들 때 실행. n_in=입력 노드 수, n_out=출력 노드 수, dim=위치 공간의 차원
        super().__init__()                       # 부모 클래스(nn.Module) 초기화. PyTorch 부품이면 항상 쓰는 관용구

        # nn.Parameter(...) = "학습으로 바뀌는 숫자"라고 PyTorch에 등록하는 것. 역전파가 이 값들만 고친다.
        self.p_in  = nn.Parameter(torch.randn(n_in, dim))    # 보내는 노드들의 위치. (n_in × dim) 무작위 값으로 시작
        self.p_out = nn.Parameter(torch.randn(n_out, dim))   # 받는 노드들의 위치. (n_out × dim) 무작위 값으로 시작
        self.log_r = nn.Parameter(torch.full((n_in,), 0.5 * math.log(dim)))  # 보내는 노드마다 장의 반경(무게). 음수가 안 되게 log로 저장
        self.amp   = nn.Parameter(torch.randn(n_in) * 2 / math.sqrt(n_in))  # 보내는 노드마다 세기. +면 흥분, -면 억제
        self.bias  = nn.Parameter(torch.zeros(n_out))        # 받는 노드마다 기본값(편향). 0으로 시작

    def weight(self):                            # 위치/반경/세기로부터 가중치 행렬을 계산하는 함수
        d2 = torch.cdist(self.p_in, self.p_out).pow(2)       # 모든 (보내는 노드, 받는 노드) 쌍의 거리를 구하고 제곱 → (n_in × n_out) 표
        r2 = torch.exp(2 * self.log_r).unsqueeze(1)          # log로 저장한 반경을 되돌리고 제곱. unsqueeze(1)은 표 모양을 맞추려고 세로로 세우는 것
        return self.amp.unsqueeze(1) * torch.exp(-d2 / (2 * r2))  # 가우시안: 가까우면 1에 가깝고 멀면 0에 가까움. 거기에 세기를 곱함

    def forward(self, x):                        # 데이터가 이 층을 통과할 때 실행되는 계산
        return x @ self.weight() + self.bias     # @ = 행렬곱. (토큰/이미지 수 × n_in) @ (n_in × n_out) → (수 × n_out), 그리고 편향 더하기


# ============================================================
# 2. 모델 만들기
# ============================================================
def field_model(dim):                            # 장 연결 모델을 만드는 함수. dim = 위치 공간 차원
    return nn.Sequential(                        # Sequential = 안에 넣은 부품들을 순서대로 통과시키는 묶음
        nn.Flatten(),                            # 28×28 이미지를 한 줄짜리 784칸 벡터로 펼침
        FieldLayer(784, 256, dim),               # 장 연결 층: 784개 → 256개
        nn.ReLU(),                               # 활성화 함수: 음수는 0으로 (비선형 꺾기)
        FieldLayer(256, 10, dim))                # 장 연결 층: 256개 → 10개 (숫자 0~9 점수)

def mlp_model():                                 # 비교용 일반 신경망
    return nn.Sequential(
        nn.Flatten(),                            # 이미지를 784칸 벡터로 펼침
        nn.Linear(784, 256),                     # 일반 층: 784×256개 가중치를 전부 저장
        nn.ReLU(),                               # 활성화 함수
        nn.Linear(256, 10))                      # 일반 층: 256×10개 가중치


# ============================================================
# 3. 학습하고 평가하는 함수
# ============================================================
def run(model, train, test, epochs=5, lr=3e-3):  # epochs=전체 데이터를 몇 바퀴 볼지, lr=학습률(한 번에 얼마나 크게 고칠지)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'   # NVIDIA GPU가 있으면 GPU, 없으면 CPU 사용
    model.to(dev)                                # 모델을 그 장치로 옮김
    opt = torch.optim.Adam(model.parameters(), lr=lr)      # 최적화기(경사하강법의 개선판). 모든 파라미터를 고칠 대상으로 등록

    for ep in range(epochs):                     # 정해진 바퀴 수만큼 반복
        model.train()                            # "지금은 학습 모드"라고 표시
        for x, y in train:                       # 학습 데이터를 128장씩 꺼냄. x=이미지, y=정답 숫자
            x, y = x.to(dev), y.to(dev)          # 데이터도 같은 장치로 옮김
            loss = F.cross_entropy(model(x), y)  # 순전파(예측) 후 정답과 비교해 오차 계산 (교차 엔트로피)
            opt.zero_grad()                      # 지난번 기울기 지우기 (안 지우면 계속 쌓임)
            loss.backward()                      # 역전파: 모든 파라미터의 기울기 계산
            opt.step()                           # 경사하강: 기울기 반대 방향으로 파라미터를 조금 고침
        print(f'  epoch {ep + 1}/{epochs} done, last loss {loss.item():.3f}')   # 한 바퀴 끝날 때마다 진행 상황 출력

    model.eval()                                 # "지금은 평가 모드"라고 표시
    correct = 0                                  # 맞힌 개수를 셀 변수
    with torch.no_grad():                        # 평가할 땐 학습 안 하니까 기울기 계산 끔 (빠르고 메모리 절약)
        for x, y in test:                        # 시험 데이터를 1000장씩 꺼냄
            pred = model(x.to(dev)).argmax(1)    # 10개 점수 중 가장 높은 칸 번호 = 모델이 고른 숫자
            correct += (pred.cpu() == y).sum().item()   # 정답과 같은 개수를 세서 더함

    params = sum(p.numel() for p in model.parameters())   # 모델의 전체 파라미터 개수 세기
    return params, correct / len(test.dataset)   # (파라미터 수, 정확도) 돌려주기


# ============================================================
# 4. 실제 실행 부분 (python field_net.py로 실행하면 여기부터 시작)
# ============================================================
if __name__ == '__main__':                       # 이 파일을 직접 실행했을 때만 아래를 실행하라는 관용구
    tf = transforms.ToTensor()                   # 이미지를 PyTorch가 계산할 수 있는 숫자 텐서로 바꾸는 변환

    # MNIST 학습용 6만 장. 'data' 폴더에 없으면 내려받음. 128장씩 섞어서 꺼냄
    train = torch.utils.data.DataLoader(
        datasets.MNIST('data', True, tf, download=True), batch_size=128, shuffle=True)
    # MNIST 시험용 1만 장. 1000장씩 꺼냄
    test  = torch.utils.data.DataLoader(
        datasets.MNIST('data', False, tf, download=True), batch_size=1000)

    print('MLP 학습 중...')
    print('MLP       (파라미터 수, 정확도) =', run(mlp_model(), train, test))    # 일반 신경망 학습 + 평가

    for d in [4, 16, 64]:                        # 위치 차원을 4, 16, 64로 바꿔 가며
        print(f'Field d={d} 학습 중...')
        print(f'Field d={d} (파라미터 수, 정확도) =', run(field_model(d), train, test))   # 장 연결 모델 학습 + 평가
