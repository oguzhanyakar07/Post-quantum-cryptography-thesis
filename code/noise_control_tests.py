"""
Control tests for the noisy Shor simulation (N = 15, a = 7)

Question: when noise is added, does the period information survive,
or do the four peaks only LOOK correct?

Run:      python3 noise_control_tests.py
Outputs:  outputs_noise/ folder next to this file (figures + results_noise.txt)

shor_rsa.py and its outputs/ folder are not touched.
"""

# ------------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------------
SEED = 2026                             # same seed as shor_rsa.py
SHOTS = 2048                            # same number of shots as shor_rsa.py
SWEEP_SHOTS = 8192                      # shots per point in the noise sweep
COMPILER_SEEDS = [2026, 1, 2, 3, 4]     # test 2 is repeated for several compilations
SWEEP_ERRORS = [0, 1e-4, 3e-4, 1e-3, 3e-3, 8e-3, 2e-2]   # error per two-qubit gate
RUN_FULL_CIRCUITS = True                # tests 3 and 4 with 12 qubits (a few minutes)

import sys
import time
import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import qiskit
import qiskit_aer
import qiskit_ibm_runtime
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs_noise"
OUTPUT_DIR.mkdir(exist_ok=True)


# Write everything printed to the screen into results_noise.txt as well
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            st.write(s)
    def flush(self):
        for st in self.streams:
            st.flush()

_log = open(OUTPUT_DIR / "results_noise.txt", "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log)


def header(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70, flush=True)


# ------------------------------------------------------------------
# CIRCUITS
# ------------------------------------------------------------------
N, a, r = 15, 7, 4
n, t = 4, 8                             # work and counting qubits, as in shor_rsa.py


def matrix_multiplier(factor):
    """Multiplication by factor mod 15 as a permutation matrix (same as shor_rsa.py)."""
    U = np.zeros((2 ** n, 2 ** n))
    for y in range(2 ** n):
        U[(factor * y) % N if y < N else y, y] = 1
    return UnitaryGate(U, label=f"x{factor}")


def short_multiplier(factor):
    """The same multiplication from a few SWAP and X gates.
    Works only because 15 = 2^4 - 1: multiplying by 2 mod 15 is a cyclic bit shift,
    and 7y = 15 - 8y (mod 15) is a shift followed by flipping all bits.
    It uses nothing about the period r, but it does not generalise to other N."""
    qc = QuantumCircuit(n, name=f"x{factor}")
    if factor == 7:
        qc.swap(0, 1)
        qc.swap(1, 2)
        qc.swap(2, 3)
        qc.x(range(n))
    elif factor == 4:
        qc.swap(0, 2)
        qc.swap(1, 3)
    elif factor != 1:
        raise ValueError("only the factors 7, 4 and 1 occur for a = 7")
    return qc.to_gate()


MULTIPLIERS = {"matrix": matrix_multiplier, "short": short_multiplier}


def build(multiplier, test):
    """test = 'shor'   : the normal circuit
              'table'  : no inverse QFT; measure q0, q1 and the work register
              'single' : work register starts in an eigenvector -> one ideal peak, k = 64"""
    counting = list(range(t))
    work = list(range(t, t + n))
    qc = QuantumCircuit(t + n, 2 + n if test == "table" else t)

    qc.h(counting)
    if test == "single":
        u1 = np.zeros(2 ** n, dtype=complex)
        for k in range(r):              # |u_1> = 1/sqrt(r) sum_k exp(-2 pi i k/r) |7^k mod 15>
            u1[pow(a, k, N)] = np.exp(-2j * np.pi * k / r) / np.sqrt(r)
        qc.initialize(u1, work)
    else:
        qc.x(work[0])
    qc.barrier()
    for j in counting:
        gate = MULTIPLIERS[multiplier](pow(a, 2 ** j, N))
        qc.append(gate.control(1), [j] + work)
    qc.barrier()

    if test == "table":
        qc.measure([0, 1] + work, range(2 + n))
        return qc
    qc.append(QFTGate(t).inverse(), counting)
    qc.barrier()
    qc.measure(counting, counting)
    return qc


# ------------------------------------------------------------------
# SCORES
# ------------------------------------------------------------------
PEAKS = [k * 2 ** t // r for k in range(r)]     # 0, 64, 128, 192


def table_score(counts):
    """Share of shots in which the work register really holds 7^x mod 15.
    Since 7^4 = 1 (mod 15), only x mod 4, that is q0 and q1, matters."""
    ok = 0
    for bits, cnt in counts.items():
        z = int(bits, 2)
        x, y = z & 3, z >> 2
        ok += cnt * (y == pow(a, x, N))
    return ok / sum(counts.values())


def peak_shares(counts):
    total = sum(counts.values())
    return [counts.get(format(k, f"0{t}b"), 0) / total for k in PEAKS]


def percent(values):
    return "  ".join(f"{100 * v:5.1f}%" for v in values)


ideal = AerSimulator()
fake = FakeBrisbane()
noisy = AerSimulator.from_backend(fake)


def compile_for_device(qc, seed=SEED):
    pm = generate_preset_pass_manager(backend=fake, optimization_level=3, seed_transpiler=seed)
    return pm.run(qc)


def run(simulator, qc, shots=SHOTS):
    return simulator.run(qc, shots=shots, seed_simulator=SEED).result().get_counts()


def run_ideal(qc):
    return run(ideal, transpile(qc, ideal))


def ecr(qc):
    return qc.count_ops().get("ecr", 0)


print(f"Python {sys.version.split()[0]} | Qiskit {qiskit.__version__} | Aer {qiskit_aer.__version__} "
      f"| qiskit-ibm-runtime {qiskit_ibm_runtime.__version__}")
print(f"Date: {datetime.datetime.now():%Y-%m-%d %H:%M}")
start = time.time()

# ------------------------------------------------------------------
# 0. CHECK: the short multipliers are correct
# ------------------------------------------------------------------
header("0. CHECK OF THE SHORT MULTIPLIERS")
for factor in (7, 4):
    M = np.abs(Operator(short_multiplier(factor).definition).data)
    assert all(np.isclose(M[(factor * y) % N, y], 1) for y in range(1, N))
    print(f"x{factor}: maps y -> {factor}y mod 15 for all y = 1, ..., 14   OK")

# ------------------------------------------------------------------
# 1. FOUR PEAKS WITHOUT ANY PERIOD INFORMATION (ideal simulator)
# ------------------------------------------------------------------
header("1. COIN-FLIP TEST: q0 AND q1 REPLACED BY RANDOM BITS (no noise)")
coin = QuantumCircuit(t, t)
coin.h(range(t))
coin.barrier()
coin.reset([0, 1])                      # destroy q0 and q1 ...
coin.h([0, 1])
coin.measure([0, 1], [0, 1])            # ... and turn them into coin flips
coin.barrier()
coin.append(QFTGate(t).inverse(), range(t))
coin.measure(range(t), range(t))
real_shares = peak_shares(run_ideal(build("matrix", "shor")))
coin_shares = peak_shares(run_ideal(coin))
print("No modular multiplication is performed in the coin-flip circuit.\n")
print(f"{'':22} {'k=0':>6} {'k=64':>7} {'k=128':>7} {'k=192':>7} | total")
print(f"{'Shor circuit':22} {percent(real_shares)} | {sum(real_shares):.0%}")
print(f"{'Coin flips':22} {percent(coin_shares)} | {sum(coin_shares):.0%}")

# ------------------------------------------------------------------
# 2. TABLE TEST: does the work register hold 7^x mod 15?
# ------------------------------------------------------------------
header("2. TABLE TEST: IS THE WORK REGISTER EQUAL TO 7^x mod 15?")
RANDOM_LEVEL = 1 / 2 ** n
print(f"Ideal: 100%.  Random work register: 1/16 = {RANDOM_LEVEL:.2%}\n")
print(f"{'circuit':8} | {'compiler seed':>13} | {'ECR':>4} | {'depth':>5} | {'ideal':>6} | {'noisy':>6}")
print("-" * 58)
table_results, compiled_table = {}, {}
for name in MULTIPLIERS:
    qc = build(name, "table")
    ideal_score = table_score(run_ideal(qc))
    table_results[name] = []
    for seed in COMPILER_SEEDS:
        isa = compile_for_device(qc, seed)
        if seed == SEED:
            compiled_table[name] = isa
        score = table_score(run(noisy, isa))
        table_results[name].append((ecr(isa), score))
        print(f"{name:8} | {seed:>13} | {ecr(isa):>4} | {isa.depth():>5} | {ideal_score:>6.1%} | {score:>6.1%}", flush=True)
print()
for name, res in table_results.items():
    e, s = zip(*res)
    print(f"{name:8}: ECR {min(e)}-{max(e)}, mean noisy score {np.mean(s):.1%} (min {min(s):.1%}, max {max(s):.1%})")
print(f"Standard error of a single score near {RANDOM_LEVEL:.2%}: "
      f"{np.sqrt(RANDOM_LEVEL * (1 - RANDOM_LEVEL) / SHOTS):.2%}")

# ------------------------------------------------------------------
# 3. NOISE SWEEP with artificial depolarizing noise
# ------------------------------------------------------------------
header("3. NOISE SWEEP (artificial depolarizing noise)")
print("Two-qubit gate error p, single-qubit gate error p/10, no readout error.\n")
sweep = {name: [] for name in MULTIPLIERS}
print(f"{'p':>7} | " + " | ".join(f"{name + ' (' + str(ecr(compiled_table[name])) + ' ECR)':>17}" for name in MULTIPLIERS))
print("-" * 48)
for p in SWEEP_ERRORS:
    model = NoiseModel(basis_gates=["ecr", "rz", "sx", "x"])
    if p > 0:
        model.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["ecr"])
        model.add_all_qubit_quantum_error(depolarizing_error(p / 10, 1), ["sx", "x"])
    simulator = AerSimulator(noise_model=model)
    for name in MULTIPLIERS:
        sweep[name].append(table_score(run(simulator, compiled_table[name], SWEEP_SHOTS)))
    print(f"{p:>7.2%} | " + " | ".join(f"{sweep[name][-1]:>17.1%}" for name in MULTIPLIERS), flush=True)

# ------------------------------------------------------------------
# 4. FULL CIRCUITS: peak share and single-peak test
# ------------------------------------------------------------------
if RUN_FULL_CIRCUITS:
    header("4. FULL 12-QUBIT CIRCUITS WITH FakeBrisbane NOISE (a few minutes)")
    print("shor  : ideal result is 25% on each of the four peaks")
    print("single: ideal result is 100% on k = 64\n")
    print(f"{'circuit':8} | {'test':6} | {'ECR':>4} | {'depth':>5} | {'k=0':>6} {'k=64':>7} {'k=128':>7} {'k=192':>7} | total")
    print("-" * 74, flush=True)
    for name in MULTIPLIERS:
        for test in ("shor", "single"):
            isa = compile_for_device(build(name, test))
            shares = peak_shares(run(noisy, isa))
            print(f"{name:8} | {test:6} | {ecr(isa):>4} | {isa.depth():>5} | {percent(shares)} | {sum(shares):.1%}", flush=True)

# ------------------------------------------------------------------
# FIGURE
# ------------------------------------------------------------------
header("FIGURE")
INK, MUTED = "#222222", "#666666"
COLORS = {"matrix": "#2a78d6", "short": "#eb6834"}
MARKERS = {"matrix": "o", "short": "s"}
LABELS = {name: f"{text} ({ecr(compiled_table[name])} ECR gates)"
          for name, text in (("matrix", "Matrix-based circuit"), ("short", "Short circuit"))}

x = np.arange(len(SWEEP_ERRORS))
fig, ax = plt.subplots(figsize=(7, 3.8))
for name in ("short", "matrix"):
    ax.plot(x, 100 * np.array(sweep[name]), color=COLORS[name], marker=MARKERS[name],
            markersize=7, linewidth=2, label=LABELS[name])
ax.axhline(100 * RANDOM_LEVEL, color=MUTED, linestyle="--", linewidth=1.2, label="Random output (6.25%)")
ax.set_xticks(x, ["0" if p == 0 else f"{100 * p:g}%" for p in SWEEP_ERRORS])
ax.set_xlabel("Error per two-qubit gate (steps not to scale)", color=INK)
ax.set_ylabel(r"Shots with correct $7^x$ mod 15 (%)", color=INK)
ax.set_ylim(0, 105)
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
path = OUTPUT_DIR / "6_noise_sweep.png"
fig.savefig(path, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"[figure saved] {path.parent.name}/{path.name}")

header("DONE")
print(f"Total time: {(time.time() - start) / 60:.1f} minutes")
print(f"All outputs are in: {OUTPUT_DIR.name}/")
