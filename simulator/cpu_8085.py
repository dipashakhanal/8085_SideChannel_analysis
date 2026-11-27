import numpy as np

def hamming_weight(byte_val):
    """Number of 1 bits in a byte."""
    return bin(byte_val & 0xFF).count('1')

def hamming_distance(byte_a, byte_b):
    """Number of differing bits between two bytes."""
    return hamming_weight(byte_a ^ byte_b)

# name: (opcode, function(acc, reg_b) -> new acc, alpha (HW weight), beta (HD weight), scale)
ALU_OPS = {
    'add': (0x80, lambda a, b: (a + b) & 0xFF, 1, 1, 1.5),
    # in ALU_OPS, alongside 'add'
    'adc': (0x88, lambda a, b: (a + b) & 0xFF, 1, 1, 1.5),   
    'sub': (0x90, lambda a, b: (a - b) & 0xFF, 1, 1, 1.6),
    'xra': (0xA8, lambda a, b: a ^ b,          1, 1, 1.4),
    'ana': (0xA0, lambda a, b: a & b,          2, 1, 2.2),
    'ora': (0xB0, lambda a, b: a | b,          1, 1, 1.5),
    'mov': (0x78, lambda a, b: b,              1, 1, 1.5),
}

class TStateGranular8085SCA:
    def __init__(self):
        self.reset()

    def reset(self):
        self.accumulator = 0x00
        self.register_b = 0x00
        self.trace_log = []

    def _mvi(self, opcode, data):
        """MVI: 2 machine cycles, 7 T-states."""
        self.trace_log.append(hamming_weight(opcode) * 0.8)
        self.trace_log.append(hamming_weight(opcode) * 1.0)
        self.trace_log.append(hamming_weight(opcode) * 0.5)
        self.trace_log.append(hamming_weight(opcode) * 0.4)
        self.trace_log.append(hamming_weight(data) * 0.7)
        self.trace_log.append(hamming_weight(data) * 1.2)
        self.trace_log.append(hamming_weight(data) * 0.6)

    def mvi_a(self, data):
        self._mvi(0x3E, data)
        self.accumulator = data & 0xFF

    def mvi_b(self, data):
        self._mvi(0x06, data)
        self.register_b = data & 0xFF

    def _alu(self, name, carry_in=0):
        opcode, func, alpha, beta, scale = ALU_OPS[name]
        old = self.accumulator
        raw = func(old, self.register_b) + (carry_in if name == 'adc' else 0)
        new = raw & 0xFF
        self.accumulator = new
        self.trace_log.append(hamming_weight(opcode) * 0.9)
        self.trace_log.append(hamming_weight(opcode) * 1.1)
        self.trace_log.append((alpha*hamming_weight(new) + beta*hamming_distance(old, new)) * scale)
        self.trace_log.append(hamming_weight(new) * 0.5)

    def _alu(self, name):
        """Generic 1-machine-cycle, 4 T-state ALU instruction using register B."""
        opcode, func, alpha, beta, scale = ALU_OPS[name]
        old = self.accumulator
        new = func(old, self.register_b) & 0xFF
        self.accumulator = new
        self.trace_log.append(hamming_weight(opcode) * 0.9)   # T1: fetch
        self.trace_log.append(hamming_weight(opcode) * 1.1)   # T2: decode
        self.trace_log.append((alpha * hamming_weight(new)
                               + beta * hamming_distance(old, new)) * scale)  # T3: ALU
        self.trace_log.append(hamming_weight(new) * 0.5)      # T4: write-back

    def add_b(self):   self._alu('add')
    def sub_b(self):   self._alu('sub')
    def xra_b(self):   self._alu('xra')
    def ana_b(self):   self._alu('ana')
    def ora_b(self):   self._alu('ora')
    def mov_a_b(self): self._alu('mov')

    # Key-independent instructions (negative controls)
    def _unary(self, opcode, func, scale):
        old = self.accumulator
        new = func(old) & 0xFF
        self.accumulator = new
        self.trace_log.append(hamming_weight(opcode) * 0.9)
        self.trace_log.append(hamming_weight(opcode) * 1.1)
        self.trace_log.append((hamming_weight(new) + hamming_distance(old, new)) * scale)
        self.trace_log.append(hamming_weight(new) * 0.5)

    def inr_a(self): self._unary(0x3C, lambda a: a + 1, 1.5)
    def dcr_a(self): self._unary(0x3D, lambda a: a - 1, 1.5)
    def cma(self):   self._unary(0x2F, lambda a: ~a, 1.4)
    def rlc(self):   self._unary(0x07, lambda a: (a << 1) | (a >> 7), 1.4)

    def get_trace(self, noise_std=0.0):
        t = np.array(self.trace_log, dtype=float)
        if noise_std > 0:
            t = t + np.random.normal(0, noise_std, size=t.shape)
        return t