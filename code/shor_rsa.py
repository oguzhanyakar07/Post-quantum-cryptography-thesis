"""
Breaking toy RSA with Shor's algorithm (N = 15)
Qiskit + Aer simulator

Run:      python3 shor_rsa.py
Outputs:  outputs/ folder (figures + results.txt)
"""

# ------------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------------
RUN_NOISY_SIMULATION = True   # IBM device noise model (may take a few minutes)
RUN_ON_IBM_HARDWARE = False   # True: run on a real IBM device (account + API key required)
SEED = 2026                   # for reproducible results
SHOTS = 2048                  # number of circuit executions

import os
import sys
import json
import random
import datetime
from math import gcd
from fractions import Fraction

import numpy as np
import matplotlib
matplotlib.use("Agg")         # save to files, do not open windows
import matplotlib.pyplot as plt

import qiskit
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, UnitaryGate
from qiskit.visualization import plot_histogram
from qiskit_aer import AerSimulator

random.seed(SEED)
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# Write everything printed to the screen into outputs/results.txt as well
class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            st.write(s)
    def flush(self):
        for st in self.streams:
            st.flush()

_log = open(os.path.join(OUTPUT_DIR, "results.txt"), "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log)


def header(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def save_figure(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[figure saved] {path}")


print(f"Qiskit version: {qiskit.__version__}")
print(f"Date: {datetime.datetime.now():%Y-%m-%d %H:%M}")


# ------------------------------------------------------------------
# 1. TOY RSA KEY AND ENCRYPTION
# ------------------------------------------------------------------
header("1. RSA KEY GENERATION AND ENCRYPTION")

p, q = 3, 5
N = p * q
phi = (p - 1) * (q - 1)
e = 3
assert gcd(e, phi) == 1
d = pow(e, -1, phi)

print(f"p = {p}, q = {q}  ->  N = {N},  phi(N) = {phi}")
print(f"Public key  (N, e) = ({N}, {e})")
print(f"Private key d = {d}   (unknown to the attacker)")


def text_to_numbers(text):
    return [ord(ch) - ord("A") for ch in text]


def numbers_to_text(nums):
    return "".join(chr(x + ord("A")) for x in nums)


# N = 15 is so small that many letters encrypt to themselves;
# the message uses letters that change under encryption (C, D, H, I, M, N).
message = "HINDI"
m = text_to_numbers(message)
assert all(0 <= x < N for x in m)
c = [pow(x, e, N) for x in m]

print(f"Plaintext  : {message} -> {m}")
print(f"Ciphertext : {c}")


# ------------------------------------------------------------------
# 2. ATTACKER: THE PERIOD IDEA (classical view, only feasible for tiny N)
# ------------------------------------------------------------------
header("2. PERIOD OF f(x) = a^x mod N  (a = 7)")

a = 7
xs = list(range(12))
ys = [pow(a, x, N) for x in xs]
print("x          :", xs)
print("7^x mod 15 :", ys)

fig, ax = plt.subplots(figsize=(7, 2.8))
ax.plot(xs, ys, "o-")
ax.set_xlabel("x")
ax.set_ylabel("7^x mod 15")
ax.set_title("f(x) = 7^x mod 15 is periodic (r = 4)")
ax.grid(alpha=0.3)
save_figure(fig, "1_period.png")


# ------------------------------------------------------------------
# 3. QUANTUM CIRCUIT
# ------------------------------------------------------------------
header("3. SHOR CIRCUIT")


def modular_multiplication_gate(a, N, n):
    """Permutation matrix |y> -> |a*y mod N> (states y >= N are left unchanged).
    The period is NOT embedded in the circuit; only the multiplication is defined."""
    dim = 2 ** n
    U = np.zeros((dim, dim))
    for y in range(dim):
        target = (a * y) % N if y < N else y
        U[target, y] = 1
    return UnitaryGate(U, label=f"x{a} mod {N}")


def shor_circuit(a, N):
    n = N.bit_length()        # work register: 4 qubits
    t = 2 * n                 # counting register: 8 qubits
    qc = QuantumCircuit(t + n, t)
    counting = list(range(t))
    work = list(range(t, t + n))

    qc.h(counting)            # superposition
    qc.x(work[0])             # work register starts in |1>
    qc.barrier()

    for j in counting:        # controlled multiplications by a^(2^j) mod N
        factor = pow(a, 2 ** j, N)
        gate = modular_multiplication_gate(factor, N, n)
        gate.label = f"x{factor}"
        controlled_gate = gate.control(1)
        qc.append(controlled_gate, [j] + work)
    qc.barrier()

    qc.append(QFTGate(t).inverse(), counting)   # inverse QFT
    qc.barrier()
    qc.measure(counting, counting)
    return qc


qc = shor_circuit(a, N)
t = qc.num_clbits
print(f"Total qubits: {qc.num_qubits}  (counting: {t}, work: {qc.num_qubits - t})")
print(f"Controlled multipliers (a^(2^j) mod N): {[pow(a, 2**j, N) for j in range(t)]}")

fig = qc.draw("mpl", fold=-1, scale=0.7)
save_figure(fig, "2_circuit.png")


# ------------------------------------------------------------------
# 4. SIMULATION AND HISTOGRAM
# ------------------------------------------------------------------
header("4. IDEAL SIMULATION")

sim = AerSimulator()
counts = sim.run(transpile(qc, sim), shots=SHOTS, seed_simulator=SEED).result().get_counts()

fig = plot_histogram(counts, figsize=(7, 3.5), title=f"Shor, N = {N}, a = {a} (ideal simulator)")
save_figure(fig, "3_histogram_ideal.png")

print(f"\n{'Outcome':>10} | {'Decimal':>7} | {'Phase':>6} | {'Frac':>5} | {'r guess':>7} | {'Count':>5}")
print("-" * 56)
for bits, cnt in sorted(counts.items(), key=lambda kv: -kv[1]):
    x = int(bits, 2)
    phase = x / 2 ** t
    frac = Fraction(phase).limit_denominator(N)
    print(f"{bits:>10} | {x:>7} | {phase:>6.4f} | {str(frac):>5} | {frac.denominator:>7} | {cnt:>5}")


# ------------------------------------------------------------------
# 5. CLASSICAL POST-PROCESSING: FROM PERIOD TO FACTORS
# ------------------------------------------------------------------
header("5. SHOR: FROM PERIOD TO FACTORS")


def find_period_quantum(a, N, seed):
    qc = shor_circuit(a, N)
    t = qc.num_clbits
    bits = list(sim.run(transpile(qc, sim), shots=1, seed_simulator=seed).result().get_counts())[0]
    phase = int(bits, 2) / 2 ** t
    r = Fraction(phase).limit_denominator(N).denominator    # continued fractions
    return r, bits, phase


def shor(N, a=None, max_attempts=10):
    for attempt in range(1, max_attempts + 1):
        a_ = a or random.randrange(2, N)
        g = gcd(a_, N)
        if g != 1:
            print(f"[{attempt}] a = {a_}: gcd(a, N) = {g} -> factor found by luck")
            return g, N // g, a_, None, attempt

        r, bits, phase = find_period_quantum(a_, N, seed=random.randrange(10**6))
        print(f"[{attempt}] a = {a_}: outcome = {bits} -> phase = {phase:.4f} -> r guess = {r}", end="  ")

        if pow(a_, r, N) != 1:
            print("FAIL (a^r mod N != 1)")
            continue
        if r % 2 == 1:
            print("FAIL (r is odd)")
            continue
        y = pow(a_, r // 2, N)
        if y == N - 1:
            print("FAIL (a^(r/2) = -1 mod N)")
            continue

        p_, q_ = gcd(y - 1, N), gcd(y + 1, N)
        print(f"SUCCESS: a^(r/2) mod N = {y}, gcd({y}-1, {N}) = {p_}, gcd({y}+1, {N}) = {q_}")
        if 1 < p_ < N:
            return p_, N // p_, a_, r, attempt
    raise RuntimeError("No factors found")


p_f, q_f, a_f, r_f, attempts = shor(N, a=7)
print(f"\nRESULT: {N} = {p_f} x {q_f}   (a = {a_f}, r = {r_f}, attempt {attempts})")


# ------------------------------------------------------------------
# 6. BREAKING RSA
# ------------------------------------------------------------------
header("6. BREAKING RSA")

phi_f = (p_f - 1) * (q_f - 1)
d_f = pow(e, -1, phi_f)
decrypted = [pow(x, d_f, N) for x in c]

print(f"Recovered factors : p = {p_f}, q = {q_f}")
print(f"phi(N)            : {phi_f}")
print(f"Recovered d       : {d_f}   (true d = {d})")
print(f"Ciphertext        : {c}")
print(f"Decrypted         : {decrypted} -> '{numbers_to_text(decrypted)}'")
assert numbers_to_text(decrypted) == message
print(">>> Using only (N, e), the attacker recovered the private key and decrypted the message.")


# ------------------------------------------------------------------
# 7. SUCCESS RATE FOR DIFFERENT VALUES OF a
# ------------------------------------------------------------------
header("7. DIFFERENT VALUES OF a (200 runs each)")


def true_period(a, N):
    r = 1
    while pow(a, r, N) != 1:
        r += 1
    return r


def success_rate(a, N, shots=200):
    qc = shor_circuit(a, N)
    t = qc.num_clbits
    mem = sim.run(transpile(qc, sim), shots=shots, memory=True, seed_simulator=SEED).result().get_memory()
    ok = 0
    for bits in mem:
        r = Fraction(int(bits, 2) / 2 ** t).limit_denominator(N).denominator
        if pow(a, r, N) == 1 and r % 2 == 0 and pow(a, r // 2, N) != N - 1:
            if 1 < gcd(pow(a, r // 2, N) - 1, N) < N:
                ok += 1
    return ok / shots


rows = []
print(f"{'a':>3} | {'true r':>6} | {'a^(r/2) mod N':>13} | {'usable':>6} | {'success':>7}")
print("-" * 48)
for a_ in range(2, N):
    if gcd(a_, N) != 1:
        continue
    r = true_period(a_, N)
    y = pow(a_, r // 2, N) if r % 2 == 0 else None
    usable = (r % 2 == 0) and (y != N - 1)
    rate = success_rate(a_, N)
    rows.append((a_, r, rate))
    print(f"{a_:>3} | {r:>6} | {str(y):>13} | {'yes' if usable else 'no':>6} | {rate:>7.0%}")

fig, ax = plt.subplots(figsize=(7, 3))
ax.bar([str(row[0]) for row in rows], [row[2] for row in rows])
ax.set_ylim(0, 1)
ax.set_xlabel("a")
ax.set_ylabel("Single-run success rate")
ax.set_title(f"N = {N}: factoring success rate by choice of a")
ax.grid(axis="y", alpha=0.3)
save_figure(fig, "4_success_by_a.png")


# ------------------------------------------------------------------
# 8. NOISY SIMULATION (IBM device model)
# ------------------------------------------------------------------
if RUN_NOISY_SIMULATION:
    header("8. NOISY SIMULATION (this step may take a few minutes)")
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane

    fake = FakeBrisbane()
    pm = generate_preset_pass_manager(backend=fake, optimization_level=3, seed_transpiler=SEED)
    isa_qc = pm.run(qc)

    print(f"Device model            : {fake.name} ({fake.num_qubits} qubits)")
    print(f"Logical circuit         : {qc.num_qubits} qubits")
    print(f"Transpiled circuit depth: {isa_qc.depth()}")
    print(f"Transpiled gate counts  : {dict(isa_qc.count_ops())}")

    counts_noisy = AerSimulator.from_backend(fake).run(isa_qc, shots=SHOTS, seed_simulator=SEED).result().get_counts()

    correct = {format(k * 2**t // 4, f"0{t}b") for k in range(4)}
    share = sum(v for k, v in counts_noisy.items() if k in correct) / sum(counts_noisy.values())
    print(f"Share on correct peaks  : ideal 100%  |  noisy {share:.0%}")
    print(f"Distinct outcomes       : ideal {len(counts)}  |  noisy {len(counts_noisy)}")

    top = dict(sorted(counts_noisy.items(), key=lambda kv: -kv[1])[:12])
    fig = plot_histogram([counts, top], legend=["Ideal simulator", f"Noisy ({fake.name} model)"],
                         figsize=(10, 4), bar_labels=False, title="Ideal vs. noisy measurement distribution")
    save_figure(fig, "5_histogram_noisy.png")


# ------------------------------------------------------------------
# 9. (OPTIONAL) REAL IBM HARDWARE
#    Once beforehand: QiskitRuntimeService.save_account(token="...", set_as_default=True)
# ------------------------------------------------------------------
if RUN_ON_IBM_HARDWARE:
    header("9. REAL IBM HARDWARE")
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

    service = QiskitRuntimeService()
    backend = service.least_busy(operational=True, simulator=False)
    print("Selected device:", backend.name)

    pm_ibm = generate_preset_pass_manager(backend=backend, optimization_level=3, seed_transpiler=SEED)
    isa_ibm = pm_ibm.run(qc)
    print("Depth:", isa_ibm.depth(), "| Gates:", dict(isa_ibm.count_ops()))

    job = Sampler(mode=backend).run([isa_ibm], shots=SHOTS)
    print("Job ID:", job.job_id(), "(may wait in queue)")
    counts_ibm = getattr(job.result()[0], "data").c.get_counts()

    with open(os.path.join(OUTPUT_DIR, "ibm_result.json"), "w") as f:
        json.dump({"device": backend.name, "date": datetime.datetime.now().isoformat(),
                   "job_id": job.job_id(), "N": N, "a": a, "counts": counts_ibm}, f, indent=2)

    fig = plot_histogram([counts, counts_ibm], legend=["Ideal", backend.name], figsize=(10, 4), bar_labels=False)
    save_figure(fig, "6_histogram_ibm.png")


header("DONE")
print(f"All outputs are in the '{OUTPUT_DIR}/' folder.")