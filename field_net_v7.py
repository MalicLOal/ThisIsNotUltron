# ============================================================
# 구형 장 네트워크 v7 = "감각은 겉에, 기억은 속에"
#
# v6.6의 약점: 순서 MNIST에서 같은 크기 LSTM에 짐 (0.9565 vs 0.9877) → 오래 기억을 못 함
# v7은 v6.6 + 범용 입구(위치표 + 값)를 바탕으로, 기억을 돕는 장치 3개를 더함
#
#   1. 노드마다 다른 잊는 속도 (timescale)
#      v6.6도 노드마다 "이전 상태 유지 비율"이 있었지만, 전부 27%에서 같이 시작했음
#      v7은 겉면은 빨리 잊고(27%) 핵심은 천천히 잊게(약 95%) 다르게 시작 → 핵심이 기억 창고가 됨
#   2. 입력에 따라 열리고 닫히는 문 (gate)
#      노드마다 "입력이 들어오면 기억을 더 남길지/더 지울지"를 배우는 값 1개 (LSTM의 문을 아주 작게 흉내)
#      처음엔 0이라 v6.6과 똑같이 시작하고, 필요하면 학습으로 생김
#   3. 연결 흔적 (trace)
#      "최근에 같이 켜졌던 핵심 노드들끼리 잠깐 더 강하게 연결" (BDH 논문에서 영감)
#      지금 상태와 닮은 과거 상태를 다시 불러옴 → 오래전 입력을 꺼내 쓰는 통로
#      연결마다 값을 저장하지 않고 과거 상태 목록으로 계산해서 파라미터가 거의 안 늘어남
#
#   + 배우는 방식: 즉시 학습(1걸음)과 끝까지 되감기의 중간인 8걸음 되감기가 기본
#   + 스위치: auto_radius (노드 수가 늘면 장 반지름을 자동으로 줄여 이웃 수를 맞춤, 실험 5탄 결과 보고 켤지 결정)
#
# 입력 형식 (모든 과제에 하나의 입구):
#   xseq = (묶음 수, 입력 순서 길이 T, 입력 점 수) — 입력 점마다 위치표(tags)가 있고, 값은 그 점의 밝기/켜짐
#   입력 하나마다 think걸음 생각, 다 넣은 뒤 extra걸음 더 생각
#   이미지: T=1, think=12 / 순서 MNIST: T=28줄, think=1, extra=4 / 글자: T=글자 수, think=2
#
# 실행: 이 파일만 돌리면 아주 작은 가짜 데이터로 모양 점검만 함 (진짜 실험은 run_overnight6.py)
# ============================================================

import math                          # 로그
import torch                         # PyTorch 본체
import torch.nn.functional as F      # relu 등
import field_net_v6_3 as M           # 노드 수(영역별) 설정값
from run_overnight3 import UniversalNet   # v6.6 + 범용 입구 (위치표 + 값)


class MemorySphere(UniversalNet):

    def __init__(self, tags, n_out, T, think=1, extra=0, trunc=8,
                 timescale=True, gate=True, trace=True, trace_window=32,
                 auto_radius=False, K=2, **kw):
        steps = T * think + extra                            # 전체 걸음 수
        super().__init__(K=K, tags=tags, steps=steps, n_classes=n_out, **kw)   # v6.6 + 범용 입구 그대로 만들기
        self.readout = torch.nn.Linear(self.n, n_out)        # 답 개수에 맞게 다시 만듦 (예전 버전은 답 10개로 고정이었음)
        self.T, self.think, self.extra = T, think, extra     # 입력 길이, 입력마다 생각 걸음, 끝난 뒤 생각 걸음
        self.trunc = trunc                                   # 되감기 길이 (1 = 즉시 학습, 0 = 끝까지)
        self.use_gate, self.use_trace = gate, trace          # 스위치 저장 (빼기 실험용)
        self.trace_window = trace_window                     # 연결 흔적이 기억하는 과거 걸음 수
        n = self.n                                           # 노드 수
        a, b = M.N_SURF, M.N_SURF + M.N_MID                  # 영역 경계 (겉면 | 중간 | 핵심)
        core = torch.zeros(n, dtype=torch.bool)              # 핵심 노드 표시
        core[b:] = True                                      # 맨 뒤 40%가 핵심
        self.register_buffer('core', core)                   # 학습 안 하는 값으로 저장
        with torch.no_grad():                                # 시작값만 바꾸는 거라 기울기 계산 끔
            if timescale:                                    # 1. 영역마다 잊는 속도를 다르게 시작
                self.hold_raw[:a] = -1.0                     #   겉면: 시그모이드(-1) ≈ 0.27 → 빨리 잊음 (감각)
                self.hold_raw[a:b] = 1.0                     #   중간: 시그모이드(1) ≈ 0.73
                self.hold_raw[b:] = 3.0                      #   핵심: 시그모이드(3) ≈ 0.95 → 천천히 잊음 (기억)
            if auto_radius:                                  # 노드 수가 1,280개보다 많으면 장 반지름을 줄임
                self.r_exc.add_(math.log((1280 / n) ** (1 / 3)))   # 부피 기준: 노드 수가 8배면 반지름 절반
        self.gate_w = torch.nn.Parameter(torch.zeros(n)) if gate else None   # 2. 문: 입력이 기억 유지 비율을 얼마나 바꿀지 (0에서 시작)
        if trace:                                            # 3. 연결 흔적
            self.trace_eta = torch.nn.Parameter(torch.full((int(core.sum()),), 0.1))   # 핵심 노드마다 흔적을 얼마나 받을지
            self.trace_decay_raw = torch.nn.Parameter(torch.tensor(2.0))   # 흔적이 얼마나 오래 가는지: 시그모이드(2) ≈ 0.88 / 걸음

    def drive_of(self, x_t, W):
        # 이번 입력 하나(묶음 x 입력 점 수) → 노드마다 받는 입력 세기 (묶음 x 노드 수)
        return x_t @ W

    def run_steps(self, xseq):
        # 입력 순서를 넣고 걸음마다 상태를 돌려줌. 돌려주는 값: (전체 걸음 상태 목록, 입력마다 마지막 걸음 상태 목록)
        bsz, T, _ = xseq.shape
        W = self.eye_weight()                                # 입력 점 → 노드 연결 (입력 점 수 x 노드 수)
        gain = 2 * torch.sigmoid(self.gain_raw)              # 증폭률 (0~2)
        brake = torch.exp(self.brake_raw)                    # 브레이크 세기
        keep_tired = torch.sigmoid(self.recover_raw)         # 피로 유지 비율
        w_wide, w_narrow = self.weight(1.0), self.weight(0.5)   # 넓은 장, 좁은 장 (연결 세기는 한 번만 계산)
        s = torch.zeros(bsz, self.n, device=xseq.device)     # 노드 상태
        tired = torch.zeros_like(s)                          # 피로도
        past = []                                            # 연결 흔적용: 과거 핵심 상태들
        if self.use_trace:
            decay = torch.sigmoid(self.trace_decay_raw)      # 흔적이 한 걸음마다 남는 비율
        states, ends = [], []                                # 전체 걸음 상태, 입력마다 마지막 상태
        step = 0                                             # 지금까지 걸음 수
        for t in range(T + (1 if self.extra else 0)):        # 입력 T개 + (있으면) 끝난 뒤 생각 묶음 1개
            n_hops = self.think if t < T else self.extra     # 이번 묶음의 걸음 수
            drive = self.drive_of(xseq[:, t], W) if t < T else 0   # 입력 (끝난 뒤엔 없음)
            for _ in range(n_hops):
                if self.trunc and step % self.trunc == 0:    # 정해진 걸음마다 과거와의 역전파 연결을 끊음
                    s, tired = s.detach(), tired.detach()
                    past = [p.detach() for p in past]        # 흔적 목록도 같이 끊음 (되감기 길이를 지키려고)
                mix = tired / (1 + tired)                    # 피곤할수록 좁은 장
                spread = (s * (1 - mix)) @ w_wide + (s * mix) @ w_narrow   # 이웃에게서 받은 신호
                u = gain * spread + drive + self.bias - brake * tired      # 받은 신호 + 입력 + 기본값 - 피로
                if self.use_trace and past:                  # 3. 연결 흔적: 지금과 닮은 과거 핵심 상태를 불러옴
                    now = s[:, self.core]                    #   지금 핵심 상태 (묶음 x 핵심 수)
                    P = torch.stack(past, 1)                 #   과거 핵심 상태들 (묶음 x 과거 수 x 핵심 수)
                    age = torch.arange(len(past), 0, -1, device=s.device, dtype=s.dtype)   # 얼마나 오래전인지 (1 = 바로 전)
                    sim = (P @ now[:, :, None]).squeeze(-1) / now.shape[1]   # 지금과 얼마나 닮았나 (묶음 x 과거 수)
                    recall = ((sim * decay ** age)[:, :, None] * P).sum(1)   # 오래될수록 약하게, 닮을수록 강하게 섞어 불러옴
                    u = u.index_add(1, self.core.nonzero().flatten(), self.trace_eta * recall)   # 핵심 노드에만 더함
                fire = torch.tanh(F.relu(u))                 # 이번 걸음에 새로 켜지는 정도 (0~1)
                hold_logit = self.hold_raw                   # 이전 상태 유지 비율 (노드마다)
                if self.use_gate and t < T:                  # 2. 문: 입력 세기에 따라 유지 비율을 올리거나 내림
                    hold_logit = hold_logit + self.gate_w * drive
                hold = torch.sigmoid(hold_logit)
                s = hold * s + (1 - hold) * fire             # 이전 상태 일부 유지 + 새로 켜진 것
                tired = keep_tired * tired + fire            # 피로 쌓기
                if self.use_trace:                           # 흔적 목록에 이번 핵심 상태 추가 (최근 것만 유지)
                    past = (past + [s[:, self.core]])[-self.trace_window:]
                states.append(s)
                step += 1
            if t < T:
                ends.append(s)                               # 입력 하나를 다 본 뒤의 상태
        return states, ends

    def forward(self, xseq, record=False):
        # 분류용: 걸음별 비중을 섞은 상태에서 답 하나 (이미지, 순서 MNIST, 기억 시험)
        states, _ = self.run_steps(xseq)
        w = torch.softmax(self.step_w, 0)                    # 걸음별 비중 (학습으로 뒤쪽 걸음을 중요하게 볼 수 있음)
        avg = (w[:, None, None] * torch.stack(states)).sum(0)
        out = self.readout(avg)                              # 답
        return (out, [st.detach() for st in states]) if record else out

    def forward_lm(self, xseq):
        # 글자 예측용: 글자마다 다 본 뒤의 상태에서 다음 글자 점수 (묶음 x 길이 x 글자 종류)
        _, ends = self.run_steps(xseq)
        return self.readout(torch.stack(ends, 1))


class ImageV7(MemorySphere):
    # 이미지용 v7: 사진 전체를 입력 하나로 보고 12걸음 생각 (위치표 = 픽셀 위치)
    def __init__(self, **kw):
        super().__init__(tags=None, n_out=10, T=1, think=12, **kw)
        # tags=None이면 범용 입구가 픽셀 위치(784 x 2)를 위치표로 씀

    def forward(self, x, record=False):
        return super().forward(x.flatten(1)[:, None, :], record)   # (묶음, 1, 784)로 바꿔서 넣음


class SeqV7(MemorySphere):
    # 순서 MNIST용 v7: 한 줄(28픽셀)씩 28걸음 + 끝난 뒤 4걸음 생각 (실험 3탄의 SeqNet과 같은 형식)
    def __init__(self, **kw):
        tags = torch.linspace(-1, 1, 28)[:, None]            # 한 줄 안 픽셀 28개의 가로 위치
        super().__init__(tags=tags, n_out=10, T=28, think=1, extra=4, **kw)

    def forward(self, x, record=False):
        return super().forward(x.view(x.shape[0], 28, 28), record)   # (묶음, 줄 28개, 픽셀 28개)


class CopyV7(MemorySphere):
    # 기억 거리 시험용 v7: 기호 하나를 보고, 방해 기호 k개를 본 뒤, 처음 기호를 맞힘
    def __init__(self, n_sym, length, **kw):
        tags = torch.linspace(-1, 1, n_sym)[:, None]         # 기호마다 입력 점 하나 (가로 위치표)
        super().__init__(tags=tags, n_out=n_sym, T=length, think=1, extra=4, **kw)


class CharV7(MemorySphere):
    # 글자 예측용 v7: 글자마다 입력 점 하나 (위치표는 2차원 무작위 자리로 고정), 글자마다 2걸음 생각
    def __init__(self, vocab, length, **kw):
        g = torch.Generator().manual_seed(7)                 # 글자 자리는 시드와 상관없이 항상 같게
        tags = torch.rand(vocab, 2, generator=g) * 2 - 1     # 글자마다 -1~1 사이 자리 (글자 수 x 2)
        kw.setdefault('think', 2)
        super().__init__(tags=tags, n_out=vocab, T=length, **kw)


if __name__ == '__main__':
    # 모양 점검: 가짜 입력을 넣어서 에러 없이 돌고, 출력 크기가 맞는지만 확인
    from run_overnight2 import set_nodes
    set_nodes(160)                                           # 점검이라 노드를 아주 적게
    m = SeqV7()
    print('순서 MNIST v7 출력:', m(torch.rand(4, 1, 28, 28)).shape, '파라미터', sum(p.numel() for p in m.parameters()))
    m = CharV7(vocab=30, length=16)
    print('글자 v7 출력:', m.forward_lm(torch.eye(30)[torch.randint(0, 30, (4, 16))]).shape)
    m = ImageV7()
    print('이미지 v7 출력:', m(torch.rand(4, 1, 28, 28)).shape)
    set_nodes(1280)
