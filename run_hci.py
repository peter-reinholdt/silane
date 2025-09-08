#!/usr/bin/env python

import pyscf
import numpy as np
import argparse
import pyci

parser = argparse.ArgumentParser()
parser.add_argument('--xyz', type=str, required=True)
parser.add_argument('--hci_epsilon_start', type=float, default=1e-1)
parser.add_argument('--hci_epsilon_end', type=float, default=1e-6)
parser.add_argument('--hci_epsilon_factor', type=float, default=1e-1)
args = parser.parse_args()

xyz = args.xyz
basis = '6-31G'

with open('molecules.txt', 'r') as f:
    for line in f:
        molecule, _, _, _, _ = line.split()
        if molecule == xyz:
            molecule, electrons, ncas, charge, spin = line.split()
            electrons = int(electrons)
            ncas = int(ncas)
            charge = int(charge)
            spin = int(spin)

m = pyscf.M(atom=xyz, basis=basis, charge=charge, spin=spin, symmetry=True)
m.max_memory = 300000 # 300 GB
mf = pyscf.scf.RHF(m)
mf.verbose = 4
mf.max_cycle = 400
mf.kernel()
mo_i, mo_e, stable_i, stable_e = mf.stability(return_status=True)
if not stable_i:
    mf.kernel(mo_i)
mf.newton().kernel()
mo_i, mo_e, stable_i, stable_e = mf.stability(return_status=True)

cas = pyscf.mcscf.CASCI(mf, ncas=ncas, nelecas=electrons)
ncore = int((mf.mo_occ.sum() - electrons)//2)
h1, ecore = cas.h1e_for_cas()
eri = pyscf.ao2mo.full(m, mf.mo_coeff[:, ncore:ncore+ncas], aosym='1').reshape(ncas, ncas, ncas, ncas)


ham = pyci.hamiltonian(ecore, h1, eri.transpose(0,2,1,3))
nelec = m.nelec
wfn = pyci.fullci_wfn(ham.nbasis, *nelec)
# hci wave function
wfn.add_hartreefock_det()
dets_added = 1
op = pyci.sparse_op(ham, wfn)
e_vals, e_vecs = op.solve(n=1, tol=1.0e-9)
old_energy = np.min(e_vals)
niter = 0

eps = args.hci_epsilon_start
print('Running HCI')
while eps >= args.hci_epsilon_end:
    dets_added = True
    while dets_added:
        # Add connected determinants to wave function via HCI
        dets_added = pyci.add_hci(ham, wfn, e_vecs[0], eps=eps)
        # Update CI matrix operator
        op.update(ham, wfn)
        # Solve CI matrix problem
        e_vals, e_vecs = op.solve(n=1)
        delta_e = old_energy - np.min(e_vals)
        old_energy = np.min(e_vals)
        niter += 1
        num_determinants = e_vecs.shape[1]
        print(f'{niter=} {eps=} {e_vals[0]=} {delta_e=} {dets_added=} {num_determinants=}')
    eps *= args.hci_epsilon_factor
