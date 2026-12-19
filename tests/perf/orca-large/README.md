# orca-large

The large molecules of ORCA's own timing benchmarks, in def2-TZVPP (Neese et al., J. Chem. Phys. 152, 224108 (2020), Sec. X and Fig. 4: vancomycin, pheophytin a and penicillin V; vancomycin's and penicillin's Hessians also in Bykov et al., Mol. Phys. 113, 1961 (2015)), here with HF in place of their DFT functionals.

Geometries: GFN2-xTB (xtb 6.7.1) optimisations from Open Babel's 3D builder (penicillin V, PubChem CID 6869; vancomycin, CID 14969, stereocentres checked against the SMILES after optimisation) and from the PDB ligand PHO ideal coordinates (pheophytin a). The vancomycin Hessian (about three days on 16 cores in ORCA, at DFT) is left out.
