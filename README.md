# Post-quantum-cryptography-thesis
Hi I am Oguzhan YAKAR from Istanbul Technical University, department of Mathematical Engineering.
This is my graduation thesis. The main question is: Can quantum algorithms break large RSA keys in a reasonable amount of time?

First, I analyze classical attacks on RSA. I break small keys with Pollard's rho and use the results, together with published GNFS records, to show that breaking RSA-2048 with classical algorithms is not feasible.

Then, I simulate Shor's algorithm with Qiskit and use it to break a toy RSA key (N = 15). I also run the circuit with a realistic noise model to show why today's quantum computers cannot yet break real RSA keys.



pollard.rho/ – classical attack experiment  
Shor/ – quantum attack experiment (Qiskit)
chapters/, main.tex – thesis text (LaTeX)
