"""
Experiment 1: Classical attack - breaking RSA with Pollard's rho
Goal: measure how the cost of breaking RSA grows with key size.
"""
import csv, math, random, time
from sympy import nextprime
import numpy as np
import matplotlib.pyplot as plt

random.seed(42)
BITS = range(32, 97, 8)   # modulus (N) sizes
REPEATS = 3               # trials per key size
E = 65537

def random_prime(k):
    # k-bit prime >= sqrt(2)*2^(k-1), so that p*q has exactly 2k bits
    while True:
        p = int(nextprime(random.randrange(math.isqrt(2**(2*k - 1)) + 1, 2**k)))
        if p < 2**k:
            return p

def rsa_keygen(bits):
    while True:
        p, q = random_prime(bits // 2), random_prime(bits // 2)
        phi = (p - 1) * (q - 1)
        if p != q and math.gcd(E, phi) == 1:
            return p, q, p * q, pow(E, -1, phi)

def pollard_rho(n):
    steps = 0
    while True:
        x = y = random.randrange(2, n); c = random.randrange(1, n); d = 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n; y = (y * y + c) % n
            d = math.gcd(abs(x - y), n); steps += 1
        if d != n:
            return d, steps

results = []
for bits in BITS:
    for t in range(REPEATS):
        p, q, n, d = rsa_keygen(bits)
        message = random.randrange(2, n)
        ciphertext = pow(message, E, n)

        start = time.perf_counter()
        p_found, steps = pollard_rho(n)
        elapsed = time.perf_counter() - start

        q_found = n // p_found
        d_found = pow(E, -1, (p_found - 1) * (q_found - 1))
        broken = p_found * q_found == n and pow(ciphertext, d_found, n) == message
        results.append([bits, t + 1, n, p_found, q_found, steps, elapsed, broken])
        print(f"{bits:3d} bit | N={n} = {p_found} x {q_found} | "
              f"{steps:>8} steps | {elapsed:9.4f} s | broken={broken}")

with open("results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["bits", "trial", "N", "p", "q", "steps", "time_s", "broken"])
    w.writerows(results)

# Mean time -> linear fit of log2(time) = a*bits + b
bits_arr = np.array(list(BITS))
mean_t = np.array([np.mean([r[6] for r in results if r[0] == b]) for b in BITS])
a, b = np.polyfit(bits_arr, np.log2(mean_t), 1)
print(f"\nFit: time ~ 2^({a:.3f} * bits {b:+.2f}) s   (theory: slope ~0.25)")
for target in (512, 1024, 2048):
    years = 2 ** (a * target + b) / (3600 * 24 * 365)
    print(f"Estimated time to break {target}-bit RSA: {years:.2e} years")
print("(For comparison: age of the universe ~1.38e10 years)")

plt.semilogy(bits_arr, mean_t, "o", label="Measured (mean)")
x = np.linspace(32, 128, 100)
plt.semilogy(x, 2 ** (a * x + b), "--", label=f"Fit: 2^({a:.2f}·bits)")
plt.xlabel("Key size (bits)"); plt.ylabel("Time to break (s)")
plt.title("Breaking RSA with Pollard's rho"); plt.legend(); plt.grid(alpha=.3)
plt.savefig("pollard_rho_plot.png", dpi=150, bbox_inches="tight")
print("Saved: results.csv, pollard_rho_plot.png")