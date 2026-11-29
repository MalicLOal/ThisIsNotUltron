# ============================================================
# 학습 방법 비교 실험: 역전파 말고 다른 방법으로 배우면 걸음이 길어져도 버틸까?
#
# 배경: v6.3은 걸음을 12번으로 늘리면 정확도가 무너졌음 (4걸음 0.9744 → 12걸음 0.9588)
#       유력한 원인 = 역전파가 틀린 정도를 12걸음 거꾸로 되감으면서 신호가 흐려지는 것
#
# 비교하는 학습 방법 4가지 (구조는 v6.3 노드 1,280개 그대로, 배우는 방법만 다름)
#   1. 역전파 (기준)      : 모든 걸음을 끝까지 거꾸로 되감으며 정확히 책임을 나눔 (지금까지 쓴 방법)
#   2. 짧은 되감기         : 2걸음까지만 되감고 그 앞은 끊음 → 되감는 길이 짧아 신호가 덜 흐려짐
#   3. 즉시 학습           : 되감기 없음. 걸음마다 "이번 걸음의 내 상태가 답에 얼마나 도움 됐나"만 보고 바로 고침
#                           (e-prop의 단순판: 흔적 없이 그 걸음만 봄)
#   4. 무작위 피드백 (DFA) : 즉시 학습 + 오답 신호를 출력층 연결이 아니라 "고정된 무작위 연결"로 노드에 뿌림
#                           → 뇌처럼 거꾸로 가는 길이 따로 있어도 배울 수 있는지 확인 (가장 생물에 가까움)
#
# 걸음 수: 6걸음, 12걸음 (각각 위 4가지 방법) + 비교용 MLP h=61
# 데이터: MNIST (위쪽 DATASET에서 'FashionMNIST'로 바꿀 수 있음)
#
# 실행: field_net_v6_3.py, test_v6_3_nodes.py, test_v6_3_efficiency.py와 같은 폴더에서
#       python test_v6_3_learning.py
# 끝나면 맨 마지막에 6걸음 표, 12걸음 표, 메모리 사용량이 나오고 result_learning_v6_3.txt에도 저장됨
# ============================================================

import math                          # 제곱근
import time                          # 학습 시간 재기
import torch                         # PyTorch 본체
import torch.nn.functional as F      # 손실 함수, relu, softmax 등
import field_net_v6_3 as M           # v6.3 모델 (이걸 물려받아서 학습 방법만 바꿈)
from test_v6_3_efficiency import table, loaders   # 정리 표 만들기, 데이터 불러오기 재사용

# --- 실험 설정 ---
STEPS_LIST = [6, 12]                 # 비교할 걸음 수
DATASET = 'MNIST'                    # 'MNIST' 또는 'FashionMNIST'
SEEDS = [0, 1, 2]                    # 시드 (오래 걸리면 [0]으로)
TRUNC = 2                            # 짧은 되감기에서 거꾸로 되감는 걸음 수
SAVE_AS = 'result_learning_v6_3.txt' # 마지막 정리 표 저장 파일

METHODS = [                          # (표에 쓸 이름, 코드 안 이름)
    ('역전파 (기준)', 'bptt'),
    (f'짧은 되감기 ({TRUNC}걸음)', 'tbptt'),
    ('즉시 학습', 'instant'),
    ('무작위 피드백', 'dfa'),
]


# ============================================================
# 1. 학습 방법을 고를 수 있는 v6.3 모델
# ============================================================
class SphereLearn(M.SphereFieldNet):
    # v6.3 모델을 그대로 물려받고, 걸음을 도는 부분과 손실 계산만 학습 방법에 맞게 바꿈

    def __init__(self, steps, method):
        super().__init__(steps=steps)                   # v6.3 모델 그대로 만들기 (노드 1,280개)
        self.method = method                            # 학습 방법 이름
        if method == 'dfa':                             # 무작위 피드백이면
            g = torch.Generator().manual_seed(777)      # 피드백 연결은 시드와 상관없이 항상 같은 무작위 값
            self.register_buffer('feedback', torch.randn(10, self.n, generator=g) / math.sqrt(10))   # 답 10개 → 노드 1,280개 고정 연결 (학습 안 함)

    def run_steps(self, x):
        # 신호를 걸음 수만큼 퍼뜨리고, 걸음마다의 노드 상태 목록과 답을 돌려줌 (v6.3과 같은 계산)
        b = x.shape[0]                                  # 이미지 수
        x = x.flatten(1)                                # (이미지 수 x 784)
        w_wide, w_narrow = self.weight(1.0), self.weight(0.5)   # 넓은 장, 좁은 장 연결 세기
        gain = 2 * torch.sigmoid(self.gain_raw)         # 증폭률 (0~2)
        drive = x @ self.eye_weight()                   # 눈 덩어리로 받은 이미지 입력
        brake = torch.exp(self.brake_raw)               # 브레이크 세기
        keep = torch.sigmoid(self.recover_raw)          # 피로 유지 비율
        s = torch.zeros(b, self.n, device=x.device)     # 노드 상태 (처음엔 꺼짐)
        tired = torch.zeros(b, self.n, device=x.device) # 피로도
        states = []                                     # 걸음별 노드 상태
        for t in range(self.steps):
            # --- 학습 방법별로 "과거와의 연결"을 끊는 곳 ---
            # detach() = 이 값은 계산에는 쓰되, 역전파가 이걸 타고 과거로 되감지는 못하게 끊음
            if self.method in ('instant', 'dfa'):       # 즉시 학습, 무작위 피드백: 매 걸음 끊음 (되감기 없음)
                s, tired = s.detach(), tired.detach()
            elif self.method == 'tbptt' and t % TRUNC == 0:   # 짧은 되감기: TRUNC걸음마다 끊음
                s, tired = s.detach(), tired.detach()
            # (역전파는 한 번도 안 끊음 → 처음 걸음까지 전부 되감음)
            mix = tired / (1 + tired)                   # 피곤할수록 좁은 장을 많이 씀
            spread = (s * (1 - mix)) @ w_wide + (s * mix) @ w_narrow   # 이웃에게서 받은 신호
            u = gain * spread + drive + self.bias - brake * tired      # 받은 신호 x 증폭 + 입력 + 기본값 - 피로 브레이크
            s = torch.tanh(F.relu(u))                   # 0~1 켜짐 정도
            tired = keep * tired + s                    # 피로도 갱신
            states.append(s)                            # 이번 걸음 상태 저장
        return states

    def forward(self, x):
        # 시험(평가)할 때: 구 전체의 걸음 평균 상태에서 답 읽기 (v6.3과 같음)
        states = self.run_steps(x)
        return self.readout(torch.stack(states).mean(0))

    def loss(self, x, y):
        # 학습할 때 손실 계산. 무작위 피드백만 특별하게 계산함
        states = self.run_steps(x)                      # 걸음별 상태
        avg = torch.stack(states).mean(0)               # 걸음 평균 상태 (이미지 수 x 노드 수)
        if self.method != 'dfa':                        # 나머지 세 방법: 보통 손실 (끊긴 곳 덕분에 되감는 길이만 달라짐)
            return F.cross_entropy(self.readout(avg), y)
        # --- 무작위 피드백 ---
        out = self.readout(avg.detach())                # 출력층은 보통대로 배움 (노드 쪽으로는 신호가 안 가게 끊음)
        ce = F.cross_entropy(out, y)                    # 출력층 손실
        err = (F.softmax(out, 1) - F.one_hot(y, 10).float()).detach()   # 오답 신호: (모델이 낸 확률 - 정답) (이미지 수 x 10)
        signal = err @ self.feedback / (self.steps * x.shape[0])        # 고정 무작위 연결로 노드마다 뿌린 신호 (이미지 수 x 노드 수)
        local = sum((s * signal).sum() for s in states) # 노드마다 "내 상태 x 받은 신호" → 이걸 줄이는 쪽으로 장이 바뀜
        return ce + local                               # 출력층 손실 + 노드 쪽 손실


# ============================================================
# 2. 학습과 평가 (v6.3의 run과 같고, 손실만 model.loss로 계산)
# ============================================================
def run_learn(model, train, test, epochs=5, lr=3e-3):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'   # GPU 있으면 GPU
    model.to(dev)
    if dev == 'cuda':
        torch.cuda.reset_peak_memory_stats()                # GPU 최대 메모리 기록 초기화
    opt = torch.optim.Adam(model.parameters(), lr=lr)       # v6.3과 같은 최적화 방법
    for ep in range(epochs):
        model.train()
        for i, (x, y) in enumerate(train):
            x, y = x.to(dev), y.to(dev)
            loss = model.loss(x, y)                         # 학습 방법에 맞는 손실
            opt.zero_grad()
            loss.backward()                                 # 끊긴 곳까지만 거꾸로 계산됨
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 기울기 자르기
            opt.step()
            if i % 100 == 0:
                print(f'    epoch {ep + 1} batch {i}/{len(train)} loss {loss.item():.3f}')
    model.eval()
    correct = 0
    with torch.no_grad():                                   # 시험은 기울기 계산 없이
        for x, y in test:
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
    params = sum(p.numel() for p in model.parameters())     # 파라미터 수
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == 'cuda' else 0.0   # 학습 중 GPU 최대 메모리 (GB)
    return params, correct / len(test.dataset), mem


def compare(results, name, make_model, train, test, use_mlp=False):
    # 같은 모델을 시드만 바꿔 여러 번 학습하고, 평균과 범위를 results 목록에 기록
    accs, secs, mems, p = [], [], [], 0
    for seed in SEEDS:
        torch.manual_seed(seed)                             # 무작위 출발점 고정
        model = make_model()
        t0 = time.time()
        if use_mlp:                                         # MLP는 v6.3의 학습 함수 그대로
            p, acc = M.run(model, train, test)
            mem = 0.0
        else:
            p, acc, mem = run_learn(model, train, test)
        secs.append(time.time() - t0)
        accs.append(acc)
        mems.append(mem)
        print(f'  {name} seed={seed}: {acc:.4f}  ({secs[-1] / 60:.1f}분, GPU 최대 {mem:.2f}GB)')
        model = None                                        # 메모리 비우기
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    mean = sum(accs) / len(accs)
    print(f'{name} | 파라미터 {p:,} | 평균 {mean:.4f} | 범위 {min(accs):.4f} ~ {max(accs):.4f}\n')
    results.append({'name': name, 'params': p, 'accs': accs, 'mean': mean, 'min': min(accs),
                    'max': max(accs), 'sec': sum(secs) / len(secs), 'mem': max(mems)})


# ============================================================
# 3. 실행
# ============================================================
def main():
    train, test = loaders(DATASET)                          # 데이터 불러오기
    mlp_res = []                                            # MLP 결과 (두 표에 공통으로 넣음)
    compare(mlp_res, 'MLP h=61', lambda: M.small_mlp(61), train, test, use_mlp=True)

    tables, mem_lines = [], []
    for steps in STEPS_LIST:                                # 6걸음, 12걸음
        print(f'===== {steps}걸음 =====\n')
        res = list(mlp_res)                                 # 표 맨 위에 MLP (기준)
        for label, method in METHODS:                       # 학습 방법 4가지
            compare(res, f'{label}', lambda m=method, s=steps: SphereLearn(s, m), train, test)
        for r in res[1:]:                                   # 메모리 사용량 정리 (MLP 제외)
            mem_lines.append(f'{steps}걸음 {r["name"]}: GPU 최대 {r["mem"]:.2f}GB')
        ref = '참고: 지난 실험 v6.3 역전파 4걸음 0.9744, 8걸음 0.9730, 12걸음 0.9588 (MNIST)'
        tables.append(table(f'{DATASET} {steps}걸음: 학습 방법 비교 (노드 1,280개)', res, 'MLP h=61',
                            ['판정 기준은 MLP. 학습 방법끼리는 평균과 범위를 직접 비교',
                             '볼 점: 12걸음에서 역전파는 떨어지는데 다른 방법은 버티는지',
                             ref]))

    text = '\n\n'.join(tables)                              # 표 이어 붙이기
    text += '\n\n 학습 중 GPU 최대 메모리 (되감기가 짧을수록 줄어드는지)\n ' + '\n '.join(mem_lines)
    print('\n' + text)
    with open(SAVE_AS, 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print(f' → 이 표들을 {SAVE_AS} 파일에도 저장했어요.')


if __name__ == '__main__':
    main()
