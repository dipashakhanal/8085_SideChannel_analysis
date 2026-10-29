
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
        """
        MVI A, data (Move Immediate): Takes 2 Machine Cycles, 7 T-States total.
        M1 Cycle (4 T-states): Opcode Fetch
        M2 Cycle (3 T-states): Immediate Data Read
        """
        # --- M1 Cycle: Opcode Fetch (0x3E) ---
        self.trace_log.append(hamming_weight(0x3E) * 0.8)  # T1: Address/Control bus
        self.trace_log.append(hamming_weight(0x3E) * 1.0)  # T2: Opcode fetch on data bus
        self.trace_log.append(hamming_weight(0x3E) * 0.5)  # T3: Internal decode
        self.trace_log.append(hamming_weight(0x3E) * 0.4)  # T4: State latch

        # --- M2 Cycle: Read Immediate Data ---
        self.trace_log.append(hamming_weight(data) * 0.7)  # T1: Address out
        self.trace_log.append(hamming_weight(data) * 1.2)  # T2: Data bus read (High leakage!)
        self.trace_log.append(hamming_weight(data) * 0.6)  # T3: Internal load into Acc
        
        self.accumulator = data & 0xFF

    def mvi_b(self, data):
        """MVI B, data: Similar structure to MVI A."""
        self.trace_log.append(hamming_weight(0x06) * 0.8)  # M1-T1
        self.trace_log.append(hamming_weight(0x06) * 1.0)  # M1-T2
        self.trace_log.append(hamming_weight(0x06) * 0.5)  # M1-T3
        self.trace_log.append(hamming_weight(0x06) * 0.4)  # M1-T4
        
        self.trace_log.append(hamming_weight(data) * 0.7)  # M2-T1
        self.trace_log.append(hamming_weight(data) * 1.2)  # M2-T2 (Data read)
        self.trace_log.append(hamming_weight(data) * 0.6)  # M2-T3
        
        self.register_b = data & 0xFF

    def add_b(self):
        """
        ADD B: Takes 1 Machine Cycle, 4 T-States.
        Performs internal ALU addition: A = A + B
        """
        old_acc = self.accumulator
        self.accumulator = (self.accumulator + self.register_b) & 0xFF
        
        # T-state breakdown for ADD B execution
        self.trace_log.append(hamming_weight(0x80) * 0.9)  # T1: Opcode fetch
        self.trace_log.append(hamming_weight(0x80) * 1.1)  # T2: Opcode decode & Reg B read
        
        # T3: ALU operation (Critical Leakage Point: combines Hamming weight & transition distance)
        alu_transition_leakage = (hamming_weight(self.accumulator) + 
                                  hamming_distance(old_acc, self.accumulator)) * 1.5
        self.trace_log.append(alu_transition_leakage)
        
        self.trace_log.append(hamming_weight(self.accumulator) * 0.5)  # T4: Write-back to Acc

    def get_trace(self):
        return self.trace_log