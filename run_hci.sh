#!/bin/bash

#SBATCH --nodes 1
#SBATCH --time 2-0:00:00
#SBATCH --job-name hci
#SBTACH --nodes 1
#SBATCH --ntasks-per-node 15
#SBATCH --account sdujk
#SBATCH --mem 1T

export PYCI_NUM_THREADS=1

parallel 'python -u run_hci.py --xyz {}  --hci_epsilon_start 0.1 --hci_epsilon_end 1e-7 --hci_epsilon_factor 0.7943282347242815 > HCI_{.}.out' ::: silane_*.xyz


