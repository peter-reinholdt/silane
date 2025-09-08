#!/usr/bin/env python

import re
import numpy as np
import matplotlib.pyplot as plt

distances = [
    "1.040",
    "1.262",
    "1.485",
    "1.708",
    "1.931",
    "2.153",
    "2.376",
    "2.599",
    "2.822",
    "3.044",
    "3.267",
    "3.490",
    "3.713",
    "3.935",
    "4.158",
]


def read_output(filename):
    epsilons = []
    energies = []
    determinants = []
    with open(filename, 'r') as f:
        for line in f:
            line = re.sub(r'np.float64\(', '', line)
            line = re.sub(r'\)', '', line)
            if 'dets_added=0' in line:
                epsilons.append(float(line.split()[1].split('=')[1]))
                energies.append(float(line.split()[2].split('=')[1]))
                determinants.append(int(line.split()[-1].split('=')[1]))
    return np.array(energies), np.array(determinants)

fig, axes = plt.subplots(5,3, figsize=(10,10))
hartree2eV = 27.211399
for i, r in enumerate(distances):
    energies, determinants = read_output(f'HCI_silane_{r}.out')
    Ecorr = hartree2eV*(energies-energies[0])
    x = i // 3
    y = i % 3
    assert determinants[0] == 1 # should be HF
    axes[x,y].plot(determinants, Ecorr, 'k-')
    axes[x,y].set_xscale("log")
    axes[x,y].set_ylabel("Correlation energy [eV]")
    axes[x,y].set_xlabel("Configuration subspace dimension") 
    axes[x,y].set_xlim(1e3, 1e7)
    imin = np.argmin(np.abs(determinants-1000))
    axes[x,y].set_ylim(Ecorr[-1]-0.1, Ecorr[imin]+0.1)
    axes[x,y].set_title(f'$r={r}\AA$')

plt.tight_layout()
plt.show()
