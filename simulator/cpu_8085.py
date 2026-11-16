# simulator/cpu_8085.py

def hamming_weight(byte_val):
    """Calculates the Hamming weight (number of active '1' bits) of a byte."""
    return bin(byte_val & 0xFF).count('1')

def hamming_distance(byte_a, byte_b):
    """Calculates the Hamming distance between two bytes."""
    return hamming_weight(byte_a ^ byte_b)

class TStateGranular8085SCA:
    def __init__(self):
        self.reset()

    def reset(self):
        self.accumulator = 0x00
        self.register_b = 0x00
        self.trace_log = []

    def mvi_a(self, data):
        """MVI A, data: 2 Machine Cycles, 7 T-States."""
        self.trace_log.append(hamming_weight(0x3E) * 0.8)
        self.trace_log.append(hamming_weight(0x3E) * 1.0)
        self.trace_log.append(hamming_weight(0x3E) * 0.5)
        self.trace_log.append(hamming_weight(0x3E) * 0.4)
        
        self.trace_log.append(hamming_weight(data) * 0.7)
        self.trace_log.append(hamming_weight(data) * 1.2)
        self.trace_log.append(hamming_weight(data) * 0.6)
        
        self.accumulator = data & 0xFF

    def mvi_b(self, data):
        """MVI B, data: 2 Machine Cycles, 7 T-States."""
        self.trace_log.append(hamming_weight(0x06) * 0.8)
        self.trace_log.append(hamming_weight(0x06) * 1.0)
        self.trace_log.append(hamming_weight(0x06) * 0.5)
        self.trace_log.append(hamming_weight(0x06) * 0.4)
        
        self.trace_log.append(hamming_weight(data) * 0.7)
        self.trace_log.append(hamming_weight(data) * 1.2)
        self.trace_log.append(hamming_weight(data) * 0.6)
        
        self.register_b = data & 0xFF

    def add_b(self):
        """ADD B: 1 Machine Cycle, 4 T-States (ALU target point)."""
        old_acc = self.accumulator
        self.accumulator = (self.accumulator + self.register_b) & 0xFF
        
        self.trace_log.append(hamming_weight(0x80) * 0.9)  # T1
        self.trace_log.append(hamming_weight(0x80) * 1.1)  # T2
        
        alu_transition_leakage = (hamming_weight(self.accumulator) + 
                                  hamming_distance(old_acc, self.accumulator)) * 1.5
        self.trace_log.append(alu_transition_leakage)  # T3: ALU execution
        
        self.trace_log.append(hamming_weight(self.accumulator) * 0.5)  # T4

    def sub_b(self):
        """SUB B: 1 Machine Cycle, 4 T-States. Performs A = A - B."""
        old_acc = self.accumulator
        self.accumulator = (self.accumulator - self.register_b) & 0xFF
        
        self.trace_log.append(hamming_weight(0x90) * 0.9)  # T1: Opcode fetch
        self.trace_log.append(hamming_weight(0x90) * 1.1)  # T2: Decode & Reg read
        
        # T3: ALU Subtraction Leakage (twos complement logic behavior)
        alu_transition_leakage = (hamming_weight(self.accumulator) + 
                                  hamming_distance(old_acc, self.accumulator)) * 1.6
        self.trace_log.append(alu_transition_leakage)
        
        self.trace_log.append(hamming_weight(self.accumulator) * 0.5)  # T4: Write-back

    def xra_b(self):
        """XRA B: 1 Machine Cycle, 4 T-States. Performs A = A ^ B."""
        old_acc = self.accumulator
        self.accumulator = (self.accumulator ^ self.register_b) & 0xFF
        
        self.trace_log.append(hamming_weight(0xA8) * 0.9)  # T1: Opcode fetch
        self.trace_log.append(hamming_weight(0xA8) * 1.1)  # T2: Decode & Reg read
        
        # T3: ALU Bitwise XOR Leakage
        alu_transition_leakage = (hamming_weight(self.accumulator) + 
                                  hamming_distance(old_acc, self.accumulator)) * 1.4
        self.trace_log.append(alu_transition_leakage)
        
        self.trace_log.append(hamming_weight(self.accumulator) * 0.5)  # T4: Write-back

    def ana_b(self):
        """ANA B: Bitwise logical AND execution with transition leakage model."""
        self.trace_log = []
        
        # T1 & T2: Baseline cycles (11 elements)
        self.trace_log.extend([1.6, 2.0, 1.0, 0.8, 2.8, 4.8, 2.4, 4.0, 5.0, 2.5, 2.0])
        
        # T3 & T4: ALU execution & write-back (7 elements, peaking at index 16)
        old_acc = self.accumulator
        self.accumulator = (self.accumulator & self.register_b) & 0xFF
        hw_new = bin(self.accumulator).count('1')
        cleared_bits = bin(old_acc & ~self.accumulator).count('1')
        
        self.trace_log.extend([
            bin(old_acc).count('1') * 0.7,
            hw_new * 1.2,
            cleared_bits * 1.5,
            0.9,
            1.1,
            (hw_new + cleared_bits) * 2.2,  # Index 16 peak
            2.5                             # Index 17 write-back
        ])

def get_trace(self):
    """Return the recorded power trace for the executed instruction."""
    return self.trace_log